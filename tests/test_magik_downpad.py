"""Tests for comfyui-magik-downpad (Magik.DownPad).

Run from the workspace root, inside an isolated dev environment (never against
production ComfyUI — see DEV_ENVIRONMENT.md):

    .dev-comfyui/dev-venv/bin/python -m unittest discover -s comfyui-magik-downpad/tests -v

The suite uses the real comfy_api + torch from the workspace dev ComfyUI
checkout (.dev-comfyui/ComfyUI, overridable via COMFYUI_ROOT). The pack is
loaded as a package through spec_from_file_location with
submodule_search_locations, mirroring ComfyUI's custom-node loader.

Coverage:
- Registration (comfy_entrypoint / ComfyExtension node list).
- Schema: node id, display name, category, input order/defaults/ranges,
  combo options, output socket, tooltips.
- execute(): constant-image resize math, centering/padding offsets,
  downscale bounds (0.0 -> 1px patch, 1.0 identity), multiple_of flooring
  (including multiple larger than the image), odd leftover margins,
  batch preservation, dtype preservation.
"""

import importlib.util
import os
import sys
import unittest

import torch


PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE_DIR = os.path.dirname(PKG_DIR)


def _find_comfyui_root():
    candidates = [
        os.environ.get("COMFYUI_ROOT", ""),
        os.path.join(WORKSPACE_DIR, ".dev-comfyui", "ComfyUI"),
    ]
    for cand in candidates:
        if cand and os.path.exists(os.path.join(cand, "folder_paths.py")):
            return os.path.abspath(cand)
    raise RuntimeError("No ComfyUI checkout found for the test suite; set COMFYUI_ROOT.")


COMFYUI_ROOT = _find_comfyui_root()
if COMFYUI_ROOT not in sys.path:
    sys.path.insert(0, COMFYUI_ROOT)

# CPU-only hosts: comfy.model_management resolves its device at import time
# from cli_args; make it take the --cpu path before anything imports it.
try:
    import comfy.cli_args as _cli_args
    if getattr(_cli_args, "args", None) is None:
        _cli_args.args = _cli_args.parser.parse_args(["--cpu"])
except Exception:
    pass

_spec = importlib.util.spec_from_file_location(
    "comfyui_magik_downpad",
    os.path.join(PKG_DIR, "__init__.py"),
    submodule_search_locations=[PKG_DIR],
)
pkg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pkg
_spec.loader.exec_module(pkg)

MagikDownPad = pkg.MagikDownPad


def run_node(image, downscale=0.90, multiple_of="64"):
    """Run MagikDownPad.execute; returns the output IMAGE tensor."""
    out = MagikDownPad.execute(image=image, downscale=downscale, multiple_of=multiple_of)
    return out.args[0]


def const_image(b, h, w, value=0.5, dtype=torch.float32):
    return torch.full((b, h, w, 3), value, dtype=dtype)


class EntrypointTests(unittest.IsolatedAsyncioTestCase):
    async def test_comfy_entrypoint_returns_extension_with_downpad(self):
        from comfy_api.latest import ComfyExtension
        ext = await pkg.comfy_entrypoint()
        self.assertIsInstance(ext, ComfyExtension)
        nodes = await ext.get_node_list()
        self.assertEqual(nodes, [MagikDownPad])


class SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = MagikDownPad.GET_SCHEMA()

    def _input(self, name):
        for inp in self.schema.inputs:
            if inp.id == name:
                return inp
        self.fail(f"input {name!r} not found in {self.schema.node_id}")

    def test_node_identity(self):
        self.assertEqual(self.schema.node_id, "Magik.DownPad")
        self.assertEqual(self.schema.display_name, "Magik DownPad \U0001FA84")
        self.assertEqual(self.schema.category, "Magik/Image/Process")

    def test_input_order(self):
        self.assertEqual([i.id for i in self.schema.inputs], ["image", "downscale", "multiple_of"])

    def test_downscale_input(self):
        inp = self._input("downscale")
        self.assertEqual(inp.default, 0.90)
        self.assertEqual(inp.min, 0.0)
        self.assertEqual(inp.max, 1.0)
        self.assertEqual(inp.step, 0.01)

    def test_multiple_of_input(self):
        inp = self._input("multiple_of")
        self.assertEqual(inp.options, ["1", "2", "4", "8", "16", "32", "64"])
        self.assertEqual(inp.default, "64")

    def test_output_socket(self):
        self.assertEqual([o.id for o in self.schema.outputs], ["IMAGE"])
        self.assertEqual(self.schema.outputs[0].display_name, "image")

    def test_all_inputs_have_tooltips(self):
        for inp in self.schema.inputs:
            self.assertTrue(getattr(inp, "tooltip", None), f"{inp.id} has no tooltip")


class ExecuteTests(unittest.TestCase):
    def test_downscale_and_center(self):
        # 100x80 image, downscale 0.9 -> 90x72 target, floored to 16 -> 80x64.
        # Centered: pad_top = (100-80)//2 = 10, pad_left = (80-64)//2 = 8.
        img = const_image(1, 100, 80)
        out = run_node(img, downscale=0.9, multiple_of="16")
        self.assertEqual(out.shape, img.shape)
        # Border rows/cols are black; interior keeps the constant value.
        self.assertTrue(torch.all(out[0, :10, :, :] == 0))
        self.assertTrue(torch.all(out[0, 90:, :, :] == 0))
        self.assertTrue(torch.all(out[0, :, :8, :] == 0))
        self.assertTrue(torch.all(out[0, :, 72:, :] == 0))
        interior = out[0, 10:90, 8:72, :]
        self.assertTrue(torch.allclose(interior, torch.full_like(interior, 0.5)))

    def test_downscale_one_is_identity(self):
        img = const_image(1, 64, 48, value=0.25)
        out = run_node(img, downscale=1.0, multiple_of="1")
        self.assertTrue(torch.allclose(out, img))

    def test_downscale_zero_yields_one_pixel_patch(self):
        img = const_image(1, 10, 10)
        out = run_node(img, downscale=0.0, multiple_of="64")
        self.assertEqual(out.shape, img.shape)
        # Centered 1px patch: offsets (10-1)//2 = 4 on both axes.
        rest = out.clone()
        rest[0, 4, 4, :] = 0
        self.assertTrue(torch.all(rest == 0))
        self.assertTrue(torch.allclose(out[0, 4, 4, :], torch.full((3,), 0.5)))

    def test_multiple_of_larger_than_image_falls_back_to_one(self):
        img = const_image(1, 10, 12)
        out = run_node(img, downscale=1.0, multiple_of="64")
        rest = out.clone()
        rest[0, 4, 5, :] = 0
        self.assertTrue(torch.all(rest == 0))
        self.assertTrue(torch.allclose(out[0, 4, 5, :], torch.full((3,), 0.5)))

    def test_multiple_of_floors_inner_size(self):
        # 50x50, downscale 1.0, multiple 32 -> inner 32x32, centered.
        img = const_image(1, 50, 50)
        out = run_node(img, downscale=1.0, multiple_of="32")
        self.assertTrue(torch.all(out[0, :9, :, :] == 0))
        self.assertTrue(torch.all(out[0, 41:, :, :] == 0))
        self.assertTrue(torch.allclose(out[0, 9:41, 9:41, :], torch.full((32, 32, 3), 0.5)))

    def test_odd_leftover_margin_pads_bottom_right(self):
        # 9x9, inner floored to 8x8 -> pad offsets (9-8)//2 = 0, so the
        # leftover pixel lands on the bottom/right edge.
        img = const_image(1, 9, 9)
        out = run_node(img, downscale=1.0, multiple_of="2")
        self.assertTrue(torch.all(out[0, 8, :, :] == 0))
        self.assertTrue(torch.all(out[0, :, 8, :] == 0))
        self.assertTrue(torch.allclose(out[0, :8, :8, :], torch.full((8, 8, 3), 0.5)))

    def test_batch_preserved(self):
        img = const_image(4, 32, 32)
        out = run_node(img, downscale=0.5, multiple_of="8")
        self.assertEqual(out.shape, (4, 32, 32, 3))
        # Each frame processed identically: inner 16x16 centered.
        for b in range(4):
            self.assertTrue(torch.all(out[b, :8, :, :] == 0))
            self.assertTrue(torch.allclose(out[b, 8:24, 8:24, :], torch.full((16, 16, 3), 0.5)))

    def test_dtype_preserved(self):
        img = const_image(1, 32, 32, dtype=torch.float64)
        out = run_node(img, downscale=0.5, multiple_of="8")
        self.assertEqual(out.dtype, torch.float64)

    def test_input_not_mutated(self):
        img = const_image(1, 32, 32)
        before = img.clone()
        run_node(img, downscale=0.5, multiple_of="8")
        self.assertTrue(torch.equal(img, before))


if __name__ == "__main__":
    unittest.main(verbosity=2)