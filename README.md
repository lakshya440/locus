# Locus — lunar boulder detection & hazard mapping

Detects boulders and craters in high-resolution lunar orbital images, measures them in metres, adds
slope (from a DEM) and shadow, and maps terrain as **safe / caution / unsafe** for a lander or rover,
in an interactive viewer with a 3D view of the recommended landing site.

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
| GeoTIFF orthophoto (LRO NAC, Chandrayaan-2 TMC/OHRC ortho) | nothing — resolution and lat/lon come from the map projection (rasterio) |
| + DEM GeoTIFF (NAC DTM, TMC DTM) in the *Elevation model* field | nothing — reprojected onto the image grid; adds slope |
| a DEM GeoTIFF alone | nothing — analysed as shaded relief (slope + craters, no boulders) |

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

## Craters (`boulder/train_craters.py`)

A second Faster R-CNN, initialised from the boulder model, trained on
[`Darshleen01/crater-boulder-moon-coco-format-small`](https://huggingface.co/datasets/Darshleen01/crater-boulder-moon-coco-format-small)
(5,000 train chips, ~400k boxes). Despite the dataset's name, every label is category 0 = **crater**;
there is no separate crater-boulder class, so this model finds craters only (boulders stay with the
boulder model). The checkpoint is picked on 300 validation chips; the 1,304-chip test split (a different
source, Roboflow "Lunar_A") is scored once at the end → `outputs/eval/craters.json`.

```bash
python -m boulder.train_craters --minutes 45      # -> models/craters/crater_frcnn.pt
```

Held-out test (1,304 lunar chips, 44,509 labelled craters; confidence threshold 0.54 chosen on validation):
**AP50 0.526**, AP50:95 0.242, precision 0.44, recall 0.58, F1 0.50 (`outputs/eval/craters.json`).

The training chips are global-mosaic tiles where craters are ~10-200 px across, so on a 0.5-1 m/px
image the model finds craters of roughly 5-200 m; smaller ones are not reliably detected.

## Terrain: slope and shadow (`boulder/terrain.py`)

* **DEM** — any raster GDAL reads (GeoTIFF, PDS) via rasterio; nodata → NaN; reprojected bilinearly onto
  the image grid when both carry a CRS, otherwise stretched over the image footprint (with a warning).
* **Slope** — 3×3 OpenCV Sobel gradients divided by 8 × pixel size → degrees. A cell is unsafe at
  ≥ 10° (caution ≥ 6°), both adjustable. Slopes over less than ~2 DEM pixels are not resolved.
* **Shadow** — pixels ≤ 45 % of their local mean brightness (81 px Gaussian window) and below 0.7 × the
  scene median, cleaned with a 3×3 opening. The local test keeps dark mare / bright highland albedo from
  counting as shadow. Cells ≥ 30 % shadow are caution, ≥ 70 % unsafe (shadowed ground can't be inspected).

**Images with only corner coordinates** (Chandrayaan-2 OHRC, PNG + PDS4 label): the DEM is sampled at each
pixel's lat/lon, then shifted to where a shaded relief of the DEM (lit like the image) best matches the image
(normalised cross-correlation, ≤150 m search). The shift is used only if it clearly improves the match;
otherwise the label coordinates are kept and the page warns that slopes may be offset by tens of metres.

The demo scenes use the LRO NAC DTM of the Chandrayaan-3 landing site (`NAC_DTM_VIKRAMSITE1`, 3 m/px):

```bash
python -m boulder.run_scene --name vikram_site --line 48378 --sample 5911 --size 4096 \
    --title "Chandrayaan-3 landing area" --dem data/dtm/NAC_DTM_VIKRAMSITE1_window.tif
```

Scenes without any DEM keep the Slope controls visible but disabled, with a link to a scene or test that has one.

Test pair: `test/aristarchus/fetch_aristarchus.py` reads a 3.2 km window of an LRO NAC orthophoto
(0.9 m/px) and its NAC DTM (3 m/px, ~1 km relief, Aristarchus crater rim) straight from the PDS server
through rasterio `/vsicurl/` windowed reads.

## Pixels to metres

`diameter_m = mean(box width, box height) × m_per_px`, where `m_per_px` is the image's ground
sampling distance (read from the PDS4 `pixel_resolution` field for OHRC). Lat/lon is interpolated
from the label's corner coordinates (approximate; not a full camera model).

## Hazard map (`boulder/hazard.py`, mirrored live in the viewer)

The image is gridded into cells (default 5 m). For each cell, boulders above the confidence threshold
whose edge lies within the footprint radius (default 5 m) give the **largest diameter** and **density**
(boulders / 100 m²). Unsafe if largest ≥ 2 m or density ≥ 3; caution if largest ≥ 1 m or density ≥ 1.
When available, the cell is also raised by **slope** (steepest DEM slope in the cell, ≥ 6° / ≥ 10°),
**shadow** (fraction of the cell, ≥ 30 % / ≥ 70 %) and **craters** (cell centre inside a crater ≥ 5 m / ≥ 30 m).
All thresholds are sliders, with Lander and Rover presets. The viewer marks the centre of the largest
fully safe area as the recommended landing point and shows the slope, shadow and detection layers
side by side.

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
boulder/analyze.py      detect -> size -> terrain -> hazard -> files
boulder/hazard.py       hazard rules
boulder/terrain.py      rasterio I/O, DEM alignment, Sobel slope, shadow mask, hillshade
boulder/train_craters.py crater detector training + evaluation
boulder/server.py       web app (upload + jobs)
viewer/template.html    interactive viewer
```
