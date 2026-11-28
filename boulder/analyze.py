"""One analysis routine shared by the CLI (run_scene) and the web server (server).

analyze(image, m_per_px, ...) -> scene dict, and writes to out_dir:
  image.jpg, detections.csv, detections.geojson, hazard.png, scene.json
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .hazard import HazardParams, boulder_table, hazard_grid, summary

Image.MAX_IMAGE_PIXELS = 400_000_000
COLORS = {0: (46, 204, 113), 1: (243, 156, 18), 2: (231, 76, 60)}
MAX_PIXELS = 64_000_000   # ~8000 x 8000; larger inputs must be cropped first


def to_uint8(a: np.ndarray) -> np.ndarray:
    """Any 2-D/3-D numeric array -> 8-bit greyscale (2-98 percentile stretch for >8-bit data)."""
    a = np.asarray(a)
    if a.ndim == 3:
        a = a[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) if a.shape[2] >= 3 else a[..., 0]
    if a.dtype == np.uint8:
        return a
    a = a.astype(np.float32)
    valid = np.isfinite(a)
    lo, hi = np.percentile(a[valid], [0.5, 99.5]) if valid.any() else (0, 1)
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    a[~valid] = 0
    return (a * 255).astype(np.uint8)


def load_image(path: Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        try:
            import tifffile
            return to_uint8(tifffile.imread(path))
        except Exception:
            pass
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I", "F"):
        return to_uint8(np.array(im))
    return np.array(im.convert("L"))


def analyze(img: np.ndarray, m_per_px: float, out_dir: Path, detector, *, name: str, title: str,
            meta: dict | None = None, geo: Callable | None = None, params: HazardParams | None = None,
            score_floor: float = 0.2, markers: list | None = None, progress: Callable | None = None) -> dict:
    """geo(lines, samples) -> (lat, lon) for pixel coordinates of `img`, or None."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    H, W = img.shape
    if H * W > MAX_PIXELS:
        raise ValueError(f"image is {W}x{H} px; crop it to at most {MAX_PIXELS / 1e6:.0f} MP first")
    if H < 64 or W < 64:
        raise ValueError("image is too small to analyse (need at least 64x64 px)")
    meta = dict(meta or {})
    warnings = []
    if m_per_px > 1.0:
        warnings.append(f"Resolution is {m_per_px} m/px. The detector needs boulders >= ~4 px, so only boulders "
                        f">= {4 * m_per_px:.1f} m can be found. Use imagery of ~0.25-0.5 m/px for landing-scale hazards.")
    if m_per_px < 0.1:
        warnings.append(f"Resolution {m_per_px} m/px is much finer than the training data (0.25 m/px); "
                        "small boulders may appear larger than the detector expects.")

    t = time.time()
    tile = min(500, H, W)
    d = detector.predict_tiled(img, tile=tile, overlap=min(64, tile // 4), batch=4, progress=progress or False)
    keep = d.scores >= score_floor
    boxes, scores = d.boxes[keep], d.scores[keep]
    tab = boulder_table(boxes, scores, m_per_px)
    lat = lon = None
    if geo is not None:
        lat, lon = geo(tab["y"], tab["x"])
    params = params or HazardParams()
    grid = hazard_grid(tab, H, W, m_per_px, params)

    Image.fromarray(img).save(out_dir / "image.jpg", quality=88)
    order = np.argsort(-tab["score"])
    rows = []
    for i in order:
        r = dict(id=len(rows) + 1, x_px=round(float(tab["x"][i]), 1), y_px=round(float(tab["y"][i]), 1),
                 w_px=round(float(tab["w_px"][i]), 1), h_px=round(float(tab["h_px"][i]), 1),
                 diameter_m=round(float(tab["diameter_m"][i]), 2), confidence=round(float(tab["score"][i]), 3),
                 lat=round(float(lat[i]), 6) if lat is not None else None,
                 lon=round(float(lon[i]), 6) if lon is not None else None)
        rows.append(r)
    fields = ["id", "x_px", "y_px", "w_px", "h_px", "diameter_m", "confidence", "lat", "lon"]
    with open(out_dir / "detections.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    if lat is not None:
        feats = [dict(type="Feature", geometry=dict(type="Point", coordinates=[r["lon"], r["lat"]]), properties=r) for r in rows]
        (out_dir / "detections.geojson").write_text(json.dumps(dict(type="FeatureCollection", features=feats)))

    ov = np.zeros((*grid["cls"].shape, 4), np.uint8)
    for k, c in COLORS.items():
        ov[grid["cls"] == k] = (*c, 110)
    Image.fromarray(ov).resize((W, H), Image.NEAREST).save(out_dir / "hazard.png")

    corners = None
    if geo is not None:
        cl = geo(np.array([0, 0, H, H], float), np.array([0, W, 0, W], float))
        corners = dict(lat=np.round(cl[0], 5).tolist(), lon=np.round(cl[1], 5).tolist())
    nan2none = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else v
    scene = dict(name=name, title=title, product=meta.get("product", name), start_time=meta.get("start_time") or "",
                 m_per_px=m_per_px, sun_elevation_deg=nan2none(meta.get("sun_elevation_deg")),
                 sun_azimuth_deg=nan2none(meta.get("sun_azimuth_deg")), source=meta.get("source", ""),
                 width=W, height=H, window=dict(size=max(H, W), width=W, height=H, **meta.get("window", {})),
                 corners=corners, detector=dict(weights=detector.weights, score_floor=score_floor),
                 default_params=params.to_dict(), summary=summary(grid), warnings=warnings,
                 runtime_s=round(time.time() - t, 1), markers=markers or [],
                 boulders=[[r["x_px"], r["y_px"], r["w_px"], r["h_px"], r["diameter_m"], r["confidence"], r["lat"], r["lon"]]
                           for r in rows])
    (out_dir / "scene.json").write_text(json.dumps(scene))
    return scene
