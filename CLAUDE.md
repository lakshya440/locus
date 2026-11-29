# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Locus detects boulders in high-resolution lunar orbital images, converts their pixel sizes to metres, and builds a safe / caution / unsafe hazard map shown in an interactive web viewer. The README has the user-facing overview and the accuracy table.

## Commands

All code runs from the project root, using the venv (Python 3.13, PyTorch on Apple MPS).

```bash
source .venv/bin/activate
python -m boulder.server                     # web app + upload, http://127.0.0.1:8765
python -m boulder.evaluate                   # accuracy on held-out split -> outputs/eval/metrics.json
python -m boulder.evaluate --configs finetuned   # one model config only (hf_original | hf_native | finetuned)
python -m boulder.finetune --epochs 30       # ~40 min on MPS; overwrites models/finetuned/boulder_frcnn_ft.pt
python -m boulder.run_scene --name vikram_site --line 48378 --sample 5911 --size 4096   # OHRC window from HF
python -m boulder.run_scene --name x --image img.tif --m-per-px 0.5                    # local image
python -m boulder.run_scene --name aris --image test/aristarchus/images/ARISTARCH10_ortho.tif --dem test/aristarchus/images/ARISTARCH10_dem.tif
python -m boulder.train_craters --minutes 45  # crater model -> models/craters/crater_frcnn.pt (~50 min on MPS)
python -m boulder.build_viewer               # static self-contained outputs/viewer/index.html
```

There is no test suite or linter. To check the viewer's inline JS, extract the `<script>` block from `viewer/template.html` and run `node --check` on it. The server serves `template.html` fresh on each request, so template edits need only a page reload. Python edits need a server restart (it holds the model in memory).

## Architecture

**Pipeline:** image → `detector.predict_tiled` (boulders, and craters with the crater model) → `hazard.boulder_table` (pixels → metres) → `terrain.terrain_layers` (shadow; slope when a DEM is given) → `hazard.hazard_grid` → files + `scene.json`. `boulder/analyze.py:analyze()` is the single entry point, shared by the CLI (`run_scene.py`) and the web server (`server.py`).

**Two weight modes with different preprocessing** (`detector.BoulderDetector`):
- `weights="hf"`: the released `Mirali33/mars-bench-boulder-detection` checkpoint. To reproduce its training pipeline it must be fed images resized to 224 px and ImageNet-normalized *before* torchvision normalizes again internally (double normalization). Feeding raw images silently degrades it.
- `weights="finetuned"` (default everywhere): the checkpoint stores its own `min_size` (1000) and smaller `anchor_sizes` (8–128). `build_model` must rebuild the same anchors or `load_state_dict` will produce a broken model. Inference uses native 500 px tiles; `finetune.py` trains on 256 px crops at the same 2× scale.

**Checkpoint loading safety:** both checkpoints are pickles. They are loaded with `torch.load(weights_only=True)` and an explicit allowlist of the OmegaConf/collections classes they reference (`_safe_load`). Do not switch to `weights_only=False` or set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`.

**Tiled inference:** 500 px tiles with 64 px overlap (matches the 500×500 training chips). Boxes cut by interior tile edges are dropped. Results are merged with NMS and then `suppress_nested`, which removes small boxes inside bigger ones that plain NMS misses.

**Terrain grid:** `terrain.terrain_layers` pools slope (max) and shadow (mean) onto a ≤1024 px grid saved as `slope.png` (uint8, 0.25°/unit), `shadow.png` (fraction ×255) and `dem.png` (R/G = 16-bit elevation between `dem_min`/`dem_max`, B = valid). Python (`hazard.quantize_terrain`) and the viewer read the same quantised values and the same cell→pixel index rule, so both produce identical maps. Crater rows in `scene.json` use the boulder row layout.

**Crater model:** `Darshleen01/crater-boulder-moon-*` has only one category (crater) despite the name. `train_craters.py` trains on it from the boulder checkpoint; it is loaded through `BoulderDetector(weights="finetuned", ckpt=...)`, which reads `min_size`/`anchor_sizes` from the checkpoint. Tiled crater inference uses `nested=False` so nested craters are kept.

**Hazard logic exists twice:** `boulder/hazard.py` (Python, used for exports and `summary`) and `computeHazard()` in `viewer/template.html` (JS, so sliders update live). Keep the rules in sync when changing either. The viewer also computes a "best site" with a chamfer distance transform. Boulder rows in `scene.json` are positional arrays: `[x, y, w_px, h_px, diameter_m, confidence, lat, lon]`.

**Viewer has two modes from one template:** `build_viewer.py` replaces the `/*__DATA__*/null` placeholder with JSON whose scene images are base64 data URIs (static, offline). `server.py` injects JSON with `server: true` and image URLs under `/files/...`, which turns on the upload panel. Demo scene titles and markers come from `viewer/scenes.json`. Uploads go to `outputs/uploads/<job>/`; anything there is listed as a scene on the next page load.

**OHRC data (`boulder/ohrc.py`):** Chandrayaan-2 OHRC `.img` files are headerless 8-bit, line-major, 12000 samples wide. `read_window` fetches only the needed byte range from the HF dataset `kallmesid/raw-lunar-ohrc`, in 8 MB chunks with retries, and caches windows as `.npy` under `data/ohrc/windows/`. Resolution, sun angles and corner lat/lon come from the PDS4 `.xml` (`parse_label`). Geolocation is a bilinear interpolation of the four corners, not a camera model. In the server, a PDS4 label paired with a PNG/JPG rescales `m_per_px` when the image is a downsampled browse product.

## Evaluation protocol

`evaluate.py` uses `Mirali33/mb-boulder_det` (Mars HiRISE, 0.25 m/px). The confidence threshold is chosen on `val` and then frozen for `test`; `test` is never used for training or selection. Diameter is `mean(w, h) × m_per_px`, the same convention used in `hazard.py`. There is no labelled lunar boulder data, so lunar accuracy is not measured. Don't describe the test numbers as lunar accuracy.

The similarly named `Gurveer05/moon-crater-boulder-detection-yolov5` (and the `Darshleen01/crater-boulder-moon-*` datasets) detect **craters only** (single class `crater`), so they are not suitable boulder models; the dataset is used only for the separate crater model.
