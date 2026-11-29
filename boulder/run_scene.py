"""Analyse a window of a Chandrayaan-2 OHRC frame hosted on Hugging Face, or a local image.

  # window of an OHRC frame streamed from HF (resolution/geo from its PDS4 label)
  python -m boulder.run_scene --name vikram_site --line 48378 --sample 5911 --size 4096

  # any local image (PNG/JPG/TIFF) at a known resolution
  python -m boulder.run_scene --name my_scene --image path/to/image.tif --m-per-px 0.5

  # GeoTIFF orthophoto + DEM (NAC / TMC DTM): resolution, lat/lon and alignment come from rasterio
  python -m boulder.run_scene --name aristarchus --image test/aristarchus/images/ARISTARCH10_ortho.tif \
      --dem test/aristarchus/images/ARISTARCH10_dem.tif

Craters are detected too when models/craters/crater_frcnn.pt exists (python -m boulder.train_craters).

Outputs go to outputs/scenes/<name>/ (image.jpg, detections.csv/.geojson, hazard.png, scene.json).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .analyze import analyze, load_image
from .detector import BoulderDetector, ROOT
from .ohrc import pixel_to_latlon, read_label, read_window

DEFAULT_PRODUCT = ("ch2_ohr_ncp_20230823T1647285085_d_img_n18/data/calibrated/20230823/"
                   "ch2_ohr_ncp_20230823T1647285085_d_img_n18.img")


def run_ohrc(name, product, line, sample, size, detector, title=None, markers=None, dem_path=None, craters=None):
    label = read_label(product)
    l0 = max(0, min(label.lines - size, line - size // 2))
    s0 = max(0, min(label.samples - size, sample - size // 2))
    img = read_window(label, l0, size, s0, size)
    print(f"[{name}] lines {l0}:{l0 + size}, samples {s0}:{s0 + size} @ {label.m_per_px} m/px")
    meta = dict(product=label.product, start_time=label.start_time, sun_elevation_deg=label.sun_elevation_deg,
                sun_azimuth_deg=label.sun_azimuth_deg, source="Chandrayaan-2 OHRC (ISRO), via HF kallmesid/raw-lunar-ohrc",
                window=dict(line0=l0, sample0=s0))
    geo = (lambda ln, sm: pixel_to_latlon(label, ln + l0, sm + s0)) if label.corners else None
    dem = dem_res = None; extra = []
    if dem_path:
        if geo is None:
            raise SystemExit("this OHRC label has no corner coordinates, so a DEM cannot be placed")
        from . import terrain as T
        dem, dem_res, note = T.dem_for_geolocated(dem_path, img, geo, label.m_per_px, label.sun_azimuth_deg, label.sun_elevation_deg)
        meta["dem_source"] = Path(dem_path).name; extra.append(note); print(f"[{name}] {note}")
    s = analyze(img, label.m_per_px, ROOT / "outputs" / "scenes" / name, detector, name=name,
                title=title or name, meta=meta, geo=geo, markers=markers, progress=True,
                dem=dem, dem_res_m=dem_res, crater_detector=craters)
    if extra:
        import json
        s["warnings"] = extra + s["warnings"]
        (ROOT / "outputs" / "scenes" / name / "scene.json").write_text(json.dumps(s))
    return s


def run_image(name, path, m_per_px, detector, title=None, dem_path=None, craters=None):
    from . import terrain as T
    from .analyze import to_uint8
    geo = None; dem = dem_res = None
    raster = None
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        try:
            raster = T.read_raster(path)
        except Exception:
            raster = None
    if raster is not None:
        img = to_uint8(raster.data)
        m_per_px = raster.res_m or m_per_px
        geo = T.pixel_to_latlon_fn(raster.transform, raster.crs)
    else:
        img = load_image(Path(path))
    if not m_per_px:
        raise SystemExit("--m-per-px is required (the image carries no map projection in metres)")
    if dem_path:
        d = T.read_raster(dem_path)
        dem = T.align(d, raster if raster is not None and raster.crs is not None else T.Raster(img.astype("float32"), None, None, None))
        dem_res = d.res_m
    return analyze(img, m_per_px, ROOT / "outputs" / "scenes" / name, detector, name=name,
                   title=title or Path(path).stem, meta=dict(product=Path(path).name, source="user image"),
                   geo=geo, progress=True, dem=dem, dem_res_m=dem_res, crater_detector=craters)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--title")
    ap.add_argument("--weights", choices=["finetuned", "hf"], default="finetuned")
    ap.add_argument("--image", help="local PNG/JPG/TIFF instead of an OHRC frame")
    ap.add_argument("--m-per-px", type=float, help="resolution of --image in metres per pixel (read from GeoTIFFs)")
    ap.add_argument("--dem", help="elevation model GeoTIFF covering --image (slope analysis)")
    ap.add_argument("--product", default=DEFAULT_PRODUCT)
    ap.add_argument("--line", type=int, help="centre line in the OHRC frame")
    ap.add_argument("--sample", type=int, help="centre sample in the OHRC frame")
    ap.add_argument("--size", type=int, default=4096)
    a = ap.parse_args()
    det = BoulderDetector(weights=a.weights)
    from .server import crater_detector
    cd = crater_detector()
    if a.image:
        s = run_image(a.name, a.image, a.m_per_px, det, a.title, dem_path=a.dem, craters=cd)
    else:
        if a.line is None or a.sample is None:
            ap.error("--line and --sample are required for OHRC frames")
        s = run_ohrc(a.name, a.product, a.line, a.sample, a.size, det, a.title, dem_path=a.dem, craters=cd)
    print(f"[{a.name}] {len(s['boulders'])} boulders, hazard {s['summary']}, {s['runtime_s']} s")


if __name__ == "__main__":
    main()
