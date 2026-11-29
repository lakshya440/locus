"""One analysis routine shared by the CLI (run_scene) and the web server (server).

analyze(image, m_per_px, ...) -> scene dict, and writes to out_dir:
  image.jpg, detections.csv, detections.geojson, hazard.png, scene.json
  + shadow.png (always), slope.png / dem.png (with a DEM), craters.csv (with a crater model),
  + layer previews: layer_slope.jpg, layer_shadow.jpg, layer_detections.jpg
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
from . import terrain as T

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


def _round_table(tab: dict) -> dict:
    """Round to the precision written to scene.json, so the Python map equals the viewer's map."""
    r = {k: np.round(v, 1) for k, v in tab.items() if k in ("x", "y", "w_px", "h_px")}
    r["diameter_m"] = np.round(tab["diameter_m"], 2); r["score"] = np.round(tab["score"], 3)
    return r


def analyze(img: np.ndarray, m_per_px: float, out_dir: Path, detector, *, name: str, title: str,
            meta: dict | None = None, geo: Callable | None = None, params: HazardParams | None = None,
            score_floor: float = 0.2, markers: list | None = None, progress: Callable | None = None,
            dem: np.ndarray | None = None, dem_res_m: float | None = None, crater_detector=None,
            detect_boulders: bool = True) -> dict:
    """geo(lines, samples) -> (lat, lon) for pixel coordinates of `img`, or None.
    dem: elevation in metres already aligned to `img` (same shape), or None."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    H, W = img.shape
    if H * W > MAX_PIXELS:
        raise ValueError(f"image is {W}x{H} px; crop it to at most {MAX_PIXELS / 1e6:.0f} MP first")
    if H < 64 or W < 64:
        raise ValueError("image is too small to analyse (need at least 64x64 px)")
    meta = dict(meta or {})
    warnings = []
    if m_per_px > 1.0 and detect_boulders:
        warnings.append(f"Resolution is {m_per_px} m/px. The detector needs boulders >= ~4 px, so only boulders "
                        f">= {4 * m_per_px:.1f} m can be found. Use imagery of ~0.25-0.5 m/px for landing-scale hazards.")
    if m_per_px < 0.1:
        warnings.append(f"Resolution {m_per_px} m/px is much finer than the training data (0.25 m/px); "
                        "small boulders may appear larger than the detector expects.")

    t = time.time()
    steps = 1 + (crater_detector is not None)
    if callable(progress):   # one progress bar across the boulder and crater passes
        sub = lambda k: (lambda done, total: progress(done + k * total, total * steps))
    else:                    # True -> print tile progress, False/None -> silent
        sub = lambda k: bool(progress)
    if detect_boulders:
        tile = min(500, H, W)
        d = detector.predict_tiled(img, tile=tile, overlap=min(64, tile // 4), batch=4, progress=sub(0))
        keep = d.scores >= score_floor
        boxes, scores = d.boxes[keep], d.scores[keep]
    else:
        boxes, scores = np.zeros((0, 4)), np.zeros(0)
    tab = _round_table(boulder_table(boxes, scores, m_per_px))

    craters = None
    if crater_detector is not None:
        tile = min(640, H, W)
        c = crater_detector.predict_tiled(img, tile=tile, overlap=min(128, tile // 4), batch=2,
                                          progress=sub(1), nested=False, nms_iou=0.3)
        k = c.scores >= 0.3
        craters = _round_table(boulder_table(c.boxes[k], c.scores[k], m_per_px))

    if dem is not None and not np.isfinite(dem).any():
        warnings.append("The elevation model does not overlap this image; slope was not computed.")
        dem = None
    terr = T.terrain_layers(img, m_per_px, dem=dem, dem_res_m=dem_res_m)
    terrain_meta = T.save_layers(terr, out_dir)
    if dem is not None and dem_res_m and dem_res_m > 2 * m_per_px:
        warnings.append(f"Elevation model is {dem_res_m:.1f} m/px: slopes over distances shorter than ~{2 * dem_res_m:.0f} m are not resolved.")
    lat = lon = None
    if geo is not None:
        lat, lon = geo(tab["y"], tab["x"])
    params = params or HazardParams()
    grid = hazard_grid(tab, H, W, m_per_px, params, terrain=terr, craters=craters)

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
    crater_rows = []
    if craters is not None:
        clat = clon = None
        if geo is not None and len(craters["x"]):
            clat, clon = geo(craters["y"], craters["x"])
        for i in np.argsort(-craters["score"]):
            crater_rows.append([round(float(craters["x"][i]), 1), round(float(craters["y"][i]), 1),
                                round(float(craters["w_px"][i]), 1), round(float(craters["h_px"][i]), 1),
                                round(float(craters["diameter_m"][i]), 2), round(float(craters["score"][i]), 3),
                                round(float(clat[i]), 6) if clat is not None else None,
                                round(float(clon[i]), 6) if clon is not None else None])
        with open(out_dir / "craters.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["x_px", "y_px", "w_px", "h_px", "diameter_m", "confidence", "lat", "lon"])
            w.writerows(crater_rows)
    _save_previews(img, terr, tab, craters, grid, params, out_dir)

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
                 terrain=terrain_meta, craters=crater_rows if craters is not None else None,
                 crater_model=getattr(crater_detector, "info", None),
                 layers=dict(slope="layer_slope.jpg" if "slope" in terr else None, shadow="layer_shadow.jpg",
                             detections="layer_detections.jpg"),
                 boulders=[[r["x_px"], r["y_px"], r["w_px"], r["h_px"], r["diameter_m"], r["confidence"], r["lat"], r["lon"]]
                           for r in rows])
    (out_dir / "scene.json").write_text(json.dumps(scene))
    return scene


def _ramp(v: np.ndarray, stops) -> np.ndarray:
    """Map 0..1 values through colour stops [(t, (r,g,b)), ...] -> uint8 RGB."""
    v = np.clip(v, 0, 1); out = np.zeros((*v.shape, 3), np.float32)
    for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:]):
        m = (v >= t0) & (v <= t1); f = ((v - t0) / max(t1 - t0, 1e-6))[m][:, None]
        out[m] = np.array(c0) * (1 - f) + np.array(c1) * f
    return out.astype(np.uint8)


SLOPE_STOPS = [(0, (26, 152, 80)), (0.3, (166, 217, 106)), (0.5, (254, 224, 139)), (0.75, (244, 109, 67)), (1, (165, 0, 38))]


def _save_previews(img, terr, tab, craters, grid, params, out_dir: Path, side: int = 900):
    """Small JPEGs for the viewer's layer gallery: slope, shadow mask, detections."""
    import cv2
    H, W = img.shape
    s = min(1.0, side / max(H, W)); w, h = max(1, int(W * s)), max(1, int(H * s))
    base = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    rgb = np.repeat(base[..., None], 3, 2).astype(np.float32)
    if "slope_full" in terr:
        sl = cv2.resize(np.nan_to_num(terr["slope_full"]), (w, h), interpolation=cv2.INTER_AREA)
        col = _ramp(sl / 20.0, SLOPE_STOPS).astype(np.float32)   # full red at 20 deg
        Image.fromarray((rgb * 0.35 + col * 0.65).astype(np.uint8)).save(out_dir / "layer_slope.jpg", quality=85)
    sh = cv2.resize(terr["shadow_full"].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    o = rgb.copy(); o[sh] = o[sh] * 0.3 + np.array([60, 140, 255]) * 0.7
    Image.fromarray(o.astype(np.uint8)).save(out_dir / "layer_shadow.jpg", quality=85)
    d = np.repeat(base[..., None], 3, 2).copy()
    keep = tab["score"] >= params.conf_thr
    for x, y, bw, bh in zip(tab["x"][keep], tab["y"][keep], tab["w_px"][keep], tab["h_px"][keep]):
        cv2.rectangle(d, (int((x - bw / 2) * s), int((y - bh / 2) * s)), (int((x + bw / 2) * s), int((y + bh / 2) * s)), (255, 196, 0), 1)
    if craters is not None:
        keep = craters["score"] >= params.crater_conf
        for x, y, dd in zip(craters["x"][keep], craters["y"][keep], (craters["w_px"][keep] + craters["h_px"][keep]) / 2):
            cv2.circle(d, (int(x * s), int(y * s)), max(2, int(dd / 2 * s)), (80, 220, 255), 1, cv2.LINE_AA)
    Image.fromarray(d).save(out_dir / "layer_detections.jpg", quality=85)
