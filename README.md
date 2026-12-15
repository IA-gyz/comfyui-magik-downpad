# Magik DownPad 🪄

Extract this folder into ComfyUI/custom_nodes/ and restart ComfyUI.
Find the node under **Magik/Image/Process**.

Downscales an image and pastes it back centered on a black canvas of the original
size, leaving a black border. Useful for shrinking the subject area or forcing the
visible region to a multiple of N while keeping output dimensions unchanged.

- Input: `image` (IMAGE; batch size kept). Output: `image` (IMAGE; same batch size
  and dimensions as the input).
- `downscale`: 0.00–1.00, default 0.90, step 0.01 — inner image size as a fraction
  of the original.
- `multiple_of`: dropdown `1`/`2`/`4`/`8`/`16`/`32`/`64`, default `64` — the inner
  size is floored to this multiple.
- Safeguards: the inner size is forced to at least 1 px, and never exceeds the
  original (it falls back to the original floored to the multiple). `downscale=0`
  yields a 1-pixel centered patch.
- Resize is bilinear (PyTorch `F.interpolate`); centering uses integer division, so
  an odd leftover margin pads one extra pixel on the bottom/right.

No extra dependencies (uses the PyTorch already shipped with ComfyUI).

## Tests

Unit tests live in `tests/` and use the real `comfy_api` + `torch` from an
isolated ComfyUI checkout — never production. Run from the workspace root:

```
.dev-comfyui/dev-venv/bin/python -m unittest discover -s comfyui-magik-downpad/tests -v
```

`COMFYUI_ROOT` can point at any ComfyUI checkout; when unset the suite falls
back to the workspace dev environment (`.dev-comfyui/ComfyUI`).
