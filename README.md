# Locus — lunar boulder detection & hazard mapping

Detects boulders in high-resolution lunar orbital images, measures them in metres, and maps
terrain as **safe / caution / unsafe** for a lander or rover, in an interactive viewer.

## Run it

```bash
source .venv/bin/activate            # or: python3 -m venv .venv && pip install -r requirements.txt
python -m boulder.server             # -> http://127.0.0.1:8765
```

In the page, use **Analyse an image** to drop in your own image:

| Input | What you provide |
|---|---|
| PNG / JPG / TIFF (8- or 16-bit) | resolution in m/px |
| Chandrayaan-2 OHRC `.img` + `.xml` (PDS4) | nothing — resolution, sun angle, lat/lon come from the label |
| PNG/JPG/TIFF + its PDS4 `.xml` | nothing (resolution rescaled if the image is a downsampled browse product) |

Images over 64 MP are centre-cropped to 8000 × 8000 px. Results (CSV, GeoJSON) can be downloaded from the page.

## Model and accuracy

Model: [`Mirali33/mars-bench-boulder-detection`](https://huggingface.co/Mirali33/mars-bench-boulder-detection)
(Faster R-CNN ResNet-50 FPN) — the only true boulder detector on Hugging Face.
(`Gurveer05/moon-crater-boulder-detection-yolov5` was checked and rejected: its only class is `crater`.)

The released model was trained with a frozen backbone on 224 px downscales, which loses small
boulders. `boulder/finetune.py` fine-tunes it on the dataset's train split at native resolution with
boulder-sized anchors and rotation/flip augmentation (all sun azimuths).

Held-out **test** split of [`Mirali33/mb-boulder_det`](https://huggingface.co/datasets/Mirali33/mb-boulder_det)
(4 HiRISE chips, 386 expert-labelled boulders, never used for training or tuning; confidence threshold chosen on val):

| Model | AP50 | AP50:95 | Precision | Recall | F1 | Diameter MAE |
|---|---|---|---|---|---|---|
| HF model as released (exact Mars-Bench preprocessing) | 0.086 | 0.014 | 0.17 | 0.17 | 0.17 | 0.35 m |
| HF model, native resolution | 0.094 | 0.019 | 0.18 | 0.19 | 0.19 | 0.33 m |
| **Fine-tuned (used by Locus)** | **0.485** | **0.118** | **0.45** | **0.55** | **0.50** | **0.30 m** |

Reproduce: `python -m boulder.evaluate` (writes `outputs/eval/metrics.json`, PR curves, overlays).

**Limits.** The test data is Mars (HiRISE 0.25 m/px), because no labelled lunar boulder set exists on
Hugging Face — lunar accuracy is not directly measured. On lunar images many detections below ~0.8
confidence are texture or crater rims; raise the confidence slider for a cleaner map. Boulders under
~4 px (≈1 m at 0.26 m/px) cannot be resolved.

## Pixels to metres

`diameter_m = mean(box width, box height) × m_per_px`, where `m_per_px` is the image's ground
sampling distance (read from the PDS4 `pixel_resolution` field for OHRC). Lat/lon is interpolated
from the label's corner coordinates (approximate; not a full camera model).

## Hazard map (`boulder/hazard.py`, mirrored live in the viewer)

The image is gridded into cells (default 5 m). For each cell, boulders above the confidence threshold
whose edge lies within the footprint radius (default 5 m) give the **largest diameter** and **density**
(boulders / 100 m²). Unsafe if largest ≥ 2 m or density ≥ 3; caution if largest ≥ 1 m or density ≥ 1;
otherwise safe. All thresholds are sliders, with Lander and Rover presets. The viewer also marks the
point with the largest boulder-free radius.

## Demo scenes (Chandrayaan-2 OHRC, 2023-08-23, 0.26 m/px)

Read straight from Hugging Face ([`kallmesid/raw-lunar-ohrc`](https://huggingface.co/datasets/kallmesid/raw-lunar-ohrc))
with HTTP range requests, so the 1 GB frame is never downloaded whole:

- **Chandrayaan-3 landing area** — 1 km square; the Vikram lander is visible (and detected).
- **Crater wall boulder field** — 800 m square on a crater's slump terraces.

```bash
python -m boulder.run_scene --name vikram_site --line 48378 --sample 5911 --size 4096
python -m boulder.run_scene --name my_scene --image path/to/image.tif --m-per-px 0.5
python -m boulder.build_viewer       # static, self-contained outputs/viewer/index.html
```

## Layout

```
boulder/detector.py     model loading (weights_only + allowlist), tiled inference, NMS
boulder/evaluate.py     accuracy on held-out images
boulder/finetune.py     fine-tuning
boulder/ohrc.py         PDS4 label parsing, range reads, geolocation
boulder/analyze.py      detect -> size -> hazard -> files
boulder/hazard.py       hazard rules
boulder/server.py       web app (upload + jobs)
viewer/template.html    interactive viewer
```
