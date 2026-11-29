"""Locus local web app: upload a lunar image, detect boulders, get a hazard map.

  python -m boulder.server            -> http://127.0.0.1:8765

Accepted uploads
  * PNG / JPG / TIFF (8- or 16-bit) + resolution in m/px
  * Chandrayaan-2 OHRC PDS4 pair: .img (raw 8-bit) + its .xml label. Resolution, sun angles
    and corner coordinates come from the label. Optional line/sample window for big frames.
  * A PDS4 .xml next to a PNG/JPG/TIFF also fills in the resolution (rescaled if the image is a
    downsampled browse product).
Images larger than 64 MP are centre-cropped to 8000 x 8000 px unless a window is given.
"""
from __future__ import annotations

import json
import shutil
import threading
import traceback
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from .analyze import MAX_PIXELS, analyze, load_image
from .detector import BoulderDetector, ROOT
from .ohrc import parse_label, pixel_to_latlon
from . import terrain as T
from .analyze import to_uint8

CRATER_CKPT = ROOT / "models" / "craters" / "crater_frcnn.pt"
_craters: BoulderDetector | None = None


def crater_detector() -> BoulderDetector | None:
    """The crater model trained by `python -m boulder.train_craters`, if present (loaded once)."""
    global _craters
    if _craters is None and CRATER_CKPT.exists():
        import torch
        ck = torch.load(CRATER_CKPT, map_location="cpu", weights_only=True)
        _craters = BoulderDetector(weights="finetuned", ckpt=CRATER_CKPT, detections_per_img=500)
        _craters.info = dict(dataset=ck.get("dataset"), classes=ck.get("classes"),
                             val_AP50=round(float(ck.get("val", {}).get("AP50", 0)), 3),
                             test_AP50=round(float(ck["test"]["AP50"]), 3) if "test" in ck else None,
                             test_f1=round(float(ck["test"]["f1"]), 3) if "test" in ck else None)
    return _craters

SCENES = ROOT / "outputs" / "scenes"
UPLOADS = ROOT / "outputs" / "uploads"
TEMPLATE = ROOT / "viewer" / "template.html"
CONFIG = ROOT / "viewer" / "scenes.json"
TESTS = ROOT / "test"
RESOURCES = ROOT / "resources"
# landing-page imagery in resources/ (role -> file); a globe video is used when present
ASSETS = {"stars": "videoframe_16871.png", "surface": "c26bf5ffef1c75b5796d82dc0df03f7b.jpg",
          "rover": "d3a46955e0ea00118106d26b180eb708.jpg", "orion": "07601a938d40dd454ddb93af6fa5d7d1.jpg",
          "moon": "moon_texture.jpg"}
VIDEO_EXT = (".mp4", ".webm", ".mov")


def find_globe_video() -> Path | None:
    vids = sorted(p for p in RESOURCES.glob("*") if p.suffix.lower() in VIDEO_EXT) if RESOURCES.is_dir() else []
    return next((p for p in vids if "globe" in p.stem.lower() or "moon" in p.stem.lower()), vids[0] if vids else None)


def asset_urls() -> dict:
    out = {k: f"/resources/{f}" for k, f in ASSETS.items() if (RESOURCES / f).is_file()}
    v = find_globe_video()
    if v:
        out["globe_video"] = f"/resources/{v.name}"
    return out
CROP = 8000

app = FastAPI(title="Locus")
_detector: BoulderDetector | None = None
_lock = threading.Lock()
JOBS: dict[str, dict] = {}


def detector() -> BoulderDetector:
    global _detector
    if _detector is None:
        _detector = BoulderDetector(weights="finetuned")
    return _detector


def scene_payload(scene: dict, base: str) -> dict:
    s = dict(scene)
    s["image"] = f"{base}/image.jpg"
    d = ROOT / base.lstrip("/").replace("files/", "outputs/", 1)
    s["files"] = {k: f"{base}/{f}" for k, f in (("csv", "detections.csv"), ("geojson", "detections.geojson"),
                                                ("craters csv", "craters.csv")) if (d / f).exists()}
    t = s.get("terrain")
    if t:
        s["terrain"] = dict(t, **{k: f"{base}/{t[k]}" for k in ("slope", "shadow", "dem") if t.get(k)})
    if s.get("layers"):
        s["layers"] = {k: (f"{base}/{v}" if v and (d / v).exists() else None) for k, v in s["layers"].items()}
    return s


def list_scenes() -> list[dict]:
    out = []
    cfg = json.loads(CONFIG.read_text()) if CONFIG.exists() else {"scenes": []}
    for sc in cfg["scenes"]:
        p = SCENES / sc["name"] / "scene.json"
        if p.exists():
            s = json.loads(p.read_text()); s.update({k: v for k, v in sc.items() if k not in ("name", "jpeg_quality")})
            out.append(scene_payload(s, f"/files/scenes/{sc['name']}"))
    for p in sorted(UPLOADS.glob("*/result/scene.json"), key=lambda q: q.stat().st_mtime):
        s = json.loads(p.read_text())
        out.append(scene_payload(s, f"/files/uploads/{p.parent.parent.name}/result"))
    return out


def list_tests() -> list[dict]:
    """Ready-made test images: test/<set>/images/<id>.png with a sibling <id>.json (needs m_per_px)."""
    out = []
    for png in sorted([*TESTS.glob("*/images/*.png"), *TESTS.glob("*/images/*.tif")]):
        js = png.with_suffix(".json")
        if not js.exists():
            continue   # e.g. a DEM GeoTIFF that belongs to another test image
        try:
            m = json.loads(js.read_text())
            res = float(m["m_per_px"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        rel = png.relative_to(TESTS).as_posix()
        when = str(m.get("observed_utc", ""))[:10]
        inc = m.get("incidence_deg")
        label = f"{png.parts[-3]} / {png.stem} ({res:g} m/px" + (", + DEM" if m.get("dem") else "") + \
            (f", incidence {inc:g}°" if inc is not None else "") + \
            (f", {when}" if when else "") + ")"
        out.append(dict(path=rel, label=label, m_per_px=res, meta=m))
    return out


@app.get("/", response_class=HTMLResponse)
def index():
    ev = ROOT / "outputs" / "eval" / "metrics.json"
    ev = json.loads(ev.read_text()) if ev.exists() else None
    if ev:
        for r in ev["results"].values():
            for sp in ("val", "test"):
                r[sp].pop("per_image", None)
    tests = [{k: t[k] for k in ("path", "label", "m_per_px")} for t in list_tests()]
    ce = ROOT / "outputs" / "eval" / "craters.json"
    ce = json.loads(ce.read_text()) if ce.exists() else None
    data = json.dumps(dict(scenes=list_scenes(), eval=ev, crater_eval=ce, server=True, tests=tests, assets=asset_urls()), separators=(",", ":"))
    return TEMPLATE.read_text().replace("/*__DATA__*/null", data)


@app.get("/resources/{name}")
def resource(name: str):
    allowed = set(ASSETS.values()) | ({v.name} if (v := find_globe_video()) else set())
    f = RESOURCES / name
    if name not in allowed or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, headers={"Cache-Control": "public, max-age=3600"})


@app.get("/files/{kind}/{path:path}")
def files(kind: str, path: str):
    base = {"scenes": SCENES, "uploads": UPLOADS}.get(kind)
    if base is None:
        raise HTTPException(404)
    f = (base / path).resolve()
    if not str(f).startswith(str(base.resolve())) or not f.is_file() or f.name.startswith("input"):
        raise HTTPException(404)
    return FileResponse(f)


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    j = JOBS.get(job_id)
    if not j:
        raise HTTPException(404, "unknown job")
    return JSONResponse({k: v for k, v in j.items() if k != "thread"})


def _save(up: UploadFile, dest: Path) -> Path:
    with open(dest, "wb") as f:
        shutil.copyfileobj(up.file, f, 16 * 1024 * 1024)
    return dest


@app.post("/api/analyze")
async def analyze_upload(image: UploadFile = File(...), label: UploadFile | None = File(None),
                         m_per_px: float | None = Form(None), title: str | None = Form(None),
                         line0: int | None = Form(None), sample0: int | None = Form(None),
                         window: int | None = Form(None), dem: UploadFile | None = File(None)):
    job_id = uuid.uuid4().hex[:10]
    d = UPLOADS / job_id; d.mkdir(parents=True, exist_ok=True)
    ext = Path(image.filename or "image").suffix.lower() or ".bin"
    img_path = _save(image, d / f"input{ext}")
    xml = None
    if label is not None and label.filename:
        xml = (_save(label, d / "input_label.xml")).read_text(errors="replace")
    dem_path = None
    if dem is not None and dem.filename:
        dem_path = _save(dem, d / f"input_dem{Path(dem.filename).suffix.lower() or '.tif'}")
    args = dict(img_path=img_path, xml=xml, m_per_px=m_per_px, title=title or Path(image.filename or "upload").stem,
                line0=line0, sample0=sample0, window=window, out=d / "result", name=f"upload_{job_id}",
                dem_path=dem_path)
    return _start_job(job_id, args, image.filename)


@app.post("/api/analyze_test")
def analyze_test(path: str = Form(...)):
    """Run the pipeline on one of the bundled test images (no upload; only listed files are allowed)."""
    t = next((t for t in list_tests() if t["path"] == path), None)
    if t is None:
        raise HTTPException(404, "unknown test image")
    job_id = uuid.uuid4().hex[:10]
    d = UPLOADS / job_id; d.mkdir(parents=True, exist_ok=True)
    m = t["meta"]
    extra = {k: m[k] for k in ("product_id", "instrument", "observed_utc", "incidence_deg", "emission_deg",
                               "phase_deg", "site", "geolocation_note", "source_img") if k in m}
    args = dict(img_path=TESTS / path, xml=None, m_per_px=t["m_per_px"], title=f"Test: {Path(path).stem}",
                line0=None, sample0=None, window=None, out=d / "result", name=f"test_{job_id}",
                meta=dict(source=f"test image test/{path}", **extra),
                dem_path=(TESTS / path).parent / m["dem"] if m.get("dem") else None)
    if "incidence_deg" in m:
        args["meta"]["sun_elevation_deg"] = round(90 - float(m["incidence_deg"]), 2)
    if "footprint_corners_lat_lon_e" in m:
        args["geo_fn"] = _test_geo(m)
    return _start_job(job_id, args, Path(path).name)


def _test_geo(m: dict):
    """Pixel -> (lat, lon) for a test window, from full-frame footprint corners in its .json (or None)."""
    try:
        fc, w = m["footprint_corners_lat_lon_e"], m["window"]
        lab = SimpleNamespace(lines=w["full_lines"], samples=w["full_samples"], corners={
            "upper_left": fc["UL"], "upper_right": fc["UR"], "lower_left": fc["LL"], "lower_right": fc["LR"]})
        l0, s0 = w["line0"], w["sample0"]
    except (KeyError, TypeError):
        return None
    return lambda ln, sm: pixel_to_latlon(lab, np.asarray(ln, float) + l0, np.asarray(sm, float) + s0)


def _start_job(job_id: str, args: dict, filename: str | None) -> dict:
    JOBS[job_id] = dict(id=job_id, status="queued", progress=0.0, message="Waiting for the detector",
                        filename=filename)
    t = threading.Thread(target=_run_job, args=(job_id, args), daemon=True)
    JOBS[job_id]["thread"] = t; t.start()
    return {"job": job_id}


def _run_job(job_id: str, a: dict):
    j = JOBS[job_id]
    try:
        j.update(status="running", message="Reading image")
        warnings, meta, geo = [], dict(source="user upload", product=a["title"]), None
        meta.update(a.get("meta") or {})
        lab = parse_label(a["xml"]) if a["xml"] else None
        if a["img_path"].suffix in (".img", ".raw", ".dat"):
            if lab is None:
                raise ValueError("a raw .img needs its PDS4 .xml label")
            raw = np.memmap(a["img_path"], np.uint8, "r")
            if raw.size != lab.lines * lab.samples:
                raise ValueError(f".img size {raw.size} B does not match label {lab.lines}x{lab.samples}")
            raw = raw.reshape(lab.lines, lab.samples)
            win = a["window"] or CROP
            win_h, win_w = min(win, lab.lines), min(win, lab.samples)
            l0 = a["line0"] if a["line0"] is not None else (lab.lines - win_h) // 2
            s0 = a["sample0"] if a["sample0"] is not None else (lab.samples - win_w) // 2
            l0 = max(0, min(lab.lines - win_h, l0)); s0 = max(0, min(lab.samples - win_w, s0))
            img = np.array(raw[l0:l0 + win_h, s0:s0 + win_w])
            if win_h < lab.lines or win_w < lab.samples:
                warnings.append(f"Frame is {lab.samples}x{lab.lines} px; analysed lines {l0}-{l0 + win_h}, "
                                f"samples {s0}-{s0 + win_w}. Set a window to analyse another part.")
            m = lab.m_per_px; scale = 1.0; img_r = None
        else:
            img_r = None; l0 = s0 = 0; scale = 1.0; dem_r = None
            if a["img_path"].suffix.lower() in (".tif", ".tiff"):
                try:
                    img_r = T.read_raster(a["img_path"])
                except Exception:
                    img_r = None
            if img_r is not None and a.get("dem_path") is None and T.is_dem(a["img_path"]):
                # only an elevation model was given: analyse its shaded relief
                dem_r = img_r
                res = img_r.res_m or a["m_per_px"]
                if not res:
                    raise ValueError("this DEM has no map projection in metres; enter its resolution (m/px)")
                img = T.hillshade(img_r.data, res); a["detect_boulders"] = False
                warnings.append("Only an elevation model was given, so the picture is a computed shaded relief. "
                                "Boulders cannot be seen in a DEM and were not detected; slope and craters were.")
            elif img_r is not None:
                img = to_uint8(img_r.data)
            else:
                img = load_image(a["img_path"])
            if img_r is not None and img_r.res_m and lab is None:
                if a["m_per_px"] and abs(a["m_per_px"] - img_r.res_m) / img_r.res_m > 0.01:
                    warnings.append(f"Using {img_r.res_m:.3f} m/px from the GeoTIFF instead of the entered {a['m_per_px']}.")
                a["m_per_px"] = img_r.res_m
                geo = T.pixel_to_latlon_fn(img_r.transform, img_r.crs) or geo
            if lab is not None:
                scale = lab.samples / img.shape[1]
                m = lab.m_per_px * scale
                if abs(scale - 1) > 0.01:
                    warnings.append(f"Image is {scale:.1f}x smaller than the labelled frame (a browse product?); "
                                    f"resolution scaled to {m:.3f} m/px. Small boulders will be lost.")
            elif a["m_per_px"]:
                m = a["m_per_px"]
            elif dem_r is not None and dem_r.res_m:
                m = dem_r.res_m
            else:
                raise ValueError("enter the image resolution (m/px) or upload its PDS4 .xml label")
            dem_full = None
            if dem_r is not None:
                dem_full = dem_r.data; a["dem_res_m"] = dem_r.res_m
            elif a.get("dem_path"):
                j.update(message="Reading elevation model")
                dr = T.read_raster(a["dem_path"])
                if img_r is not None and img_r.crs is not None and dr.crs is not None:
                    dem_full = T.align(dr, img_r)
                else:
                    dem_full = T.align(dr, T.Raster(img.astype(np.float32), None, None, None))
                    warnings.append("The image or the DEM has no map projection, so the DEM was stretched over the "
                                    "image footprint. Check that both cover exactly the same area.")
                a["dem_res_m"] = dr.res_m
            if img.size > MAX_PIXELS:
                H, W = img.shape; h, w = min(H, CROP), min(W, CROP)
                l0, s0 = (H - h) // 2, (W - w) // 2
                img = img[l0:l0 + h, s0:s0 + w]
                if dem_full is not None:
                    dem_full = dem_full[l0:l0 + h, s0:s0 + w]
                if geo is not None and img_r is not None:
                    g0 = geo; geo = lambda ln, sm, g0=g0, l0=l0, s0=s0: g0(np.asarray(ln) + l0, np.asarray(sm) + s0)
                warnings.append(f"Image is {W}x{H} px; analysed the central {w}x{h} px.")
            a["dem"] = dem_full
        if a["m_per_px"] and lab is not None and abs(a["m_per_px"] - m) > 1e-6:
            warnings.append(f"Using {m:.3f} m/px from the label instead of the entered value {a['m_per_px']}.")
        if a.get("geo_fn") is not None:
            geo = a["geo_fn"]
        if lab is not None:
            meta.update(product=lab.product, start_time=lab.start_time, sun_elevation_deg=lab.sun_elevation_deg,
                        sun_azimuth_deg=lab.sun_azimuth_deg, source="PDS4 label", window=dict(line0=l0, sample0=s0))
            if lab.corners:
                geo = lambda ln, sm: pixel_to_latlon(lab, (ln + l0) * scale, (sm + s0) * scale)
        # a DEM for an image that has lat/lon but no map projection: place it by lat/lon, refine by terrain shading
        if a.get("dem_path") and geo is not None and (img_r is None or img_r.crs is None):
            j.update(message="Aligning elevation model")
            a["dem"], a["dem_res_m"], note = T.dem_for_geolocated(
                a["dem_path"], img, geo, m, meta.get("sun_azimuth_deg"), meta.get("sun_elevation_deg"))
            warnings = [w for w in warnings if "stretched over the image footprint" not in w] + [note]
        cd = crater_detector()
        boulders_on = a.get("detect_boulders", True)
        j.update(message="Detecting " + " and ".join(w for w, on in (("boulders", boulders_on), ("craters", cd)) if on),
                 progress=0.02)

        def prog(done, total):
            what = "boulders" if boulders_on and (cd is None or done / total < 0.5) else "craters"
            j.update(progress=round(0.02 + 0.9 * done / total, 3), message=f"Detecting {what}: {done / total * 100:.0f}%")

        with _lock:
            scene = analyze(img, m, a["out"], detector(), name=a["name"], title=a["title"], meta=meta, geo=geo,
                            progress=prog, dem=a.get("dem"), dem_res_m=a.get("dem_res_m"), crater_detector=cd,
                            detect_boulders=boulders_on)
        scene["warnings"] = warnings + scene.get("warnings", [])
        (a["out"] / "scene.json").write_text(json.dumps(scene))
        bits = [f"{len(scene['boulders'])} candidate boulders"]
        if scene.get("craters") is not None:
            bits.append(f"{len(scene['craters'])} craters")
        if scene.get("terrain", {}).get("slope"):
            bits.append(f"max slope {scene['terrain']['slope_max']:.0f}°")
        j.update(status="done", progress=1.0, message="Found " + ", ".join(bits),
                 scene=scene_payload(scene, f"/files/uploads/{job_id}/result"))
    except Exception as e:  # report to the page
        traceback.print_exc()
        j.update(status="error", message=str(e))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    detector()  # load weights before the first request
    print(f"Locus running at http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
