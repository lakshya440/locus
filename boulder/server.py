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

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from .analyze import MAX_PIXELS, analyze, load_image
from .detector import BoulderDetector, ROOT
from .ohrc import parse_label, pixel_to_latlon

SCENES = ROOT / "outputs" / "scenes"
UPLOADS = ROOT / "outputs" / "uploads"
TEMPLATE = ROOT / "viewer" / "template.html"
CONFIG = ROOT / "viewer" / "scenes.json"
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
    s["files"] = {k: f"{base}/{f}" for k, f in (("csv", "detections.csv"), ("geojson", "detections.geojson"))
                  if (ROOT / base.lstrip("/").replace("files/", "outputs/", 1) / f).exists()}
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


@app.get("/", response_class=HTMLResponse)
def index():
    ev = ROOT / "outputs" / "eval" / "metrics.json"
    ev = json.loads(ev.read_text()) if ev.exists() else None
    if ev:
        for r in ev["results"].values():
            for sp in ("val", "test"):
                r[sp].pop("per_image", None)
    data = json.dumps(dict(scenes=list_scenes(), eval=ev, server=True), separators=(",", ":"))
    return TEMPLATE.read_text().replace("/*__DATA__*/null", data)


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
                         window: int | None = Form(None)):
    job_id = uuid.uuid4().hex[:10]
    d = UPLOADS / job_id; d.mkdir(parents=True, exist_ok=True)
    ext = Path(image.filename or "image").suffix.lower() or ".bin"
    img_path = _save(image, d / f"input{ext}")
    xml = None
    if label is not None and label.filename:
        xml = (_save(label, d / "input_label.xml")).read_text(errors="replace")
    JOBS[job_id] = dict(id=job_id, status="queued", progress=0.0, message="Waiting for the detector",
                        filename=image.filename)
    args = dict(img_path=img_path, xml=xml, m_per_px=m_per_px, title=title or Path(image.filename or "upload").stem,
                line0=line0, sample0=sample0, window=window, out=d / "result", name=f"upload_{job_id}")
    t = threading.Thread(target=_run_job, args=(job_id, args), daemon=True)
    JOBS[job_id]["thread"] = t; t.start()
    return {"job": job_id}


def _run_job(job_id: str, a: dict):
    j = JOBS[job_id]
    try:
        j.update(status="running", message="Reading image")
        warnings, meta, geo = [], dict(source="user upload", product=a["title"]), None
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
            m = lab.m_per_px; scale = 1.0
        else:
            img = load_image(a["img_path"]); l0 = s0 = 0; scale = 1.0
            if lab is not None:
                scale = lab.samples / img.shape[1]
                m = lab.m_per_px * scale
                if abs(scale - 1) > 0.01:
                    warnings.append(f"Image is {scale:.1f}x smaller than the labelled frame (a browse product?); "
                                    f"resolution scaled to {m:.3f} m/px. Small boulders will be lost.")
            elif a["m_per_px"]:
                m = a["m_per_px"]
            else:
                raise ValueError("enter the image resolution (m/px) or upload its PDS4 .xml label")
            if img.size > MAX_PIXELS:
                H, W = img.shape; h, w = min(H, CROP), min(W, CROP)
                l0, s0 = (H - h) // 2, (W - w) // 2
                img = img[l0:l0 + h, s0:s0 + w]
                warnings.append(f"Image is {W}x{H} px; analysed the central {w}x{h} px.")
        if a["m_per_px"] and lab is not None and abs(a["m_per_px"] - m) > 1e-6:
            warnings.append(f"Using {m:.3f} m/px from the label instead of the entered value {a['m_per_px']}.")
        if lab is not None:
            meta.update(product=lab.product, start_time=lab.start_time, sun_elevation_deg=lab.sun_elevation_deg,
                        sun_azimuth_deg=lab.sun_azimuth_deg, source="PDS4 label", window=dict(line0=l0, sample0=s0))
            if lab.corners:
                geo = lambda ln, sm: pixel_to_latlon(lab, (ln + l0) * scale, (sm + s0) * scale)
        j.update(message="Detecting boulders", progress=0.02)

        def prog(done, total):
            j.update(progress=round(0.02 + 0.93 * done / total, 3), message=f"Detecting boulders: tile {done}/{total}")

        with _lock:
            scene = analyze(img, m, a["out"], detector(), name=a["name"], title=a["title"], meta=meta, geo=geo,
                            progress=prog)
        scene["warnings"] = warnings + scene.get("warnings", [])
        (a["out"] / "scene.json").write_text(json.dumps(scene))
        j.update(status="done", progress=1.0, message=f"Found {len(scene['boulders'])} candidate boulders",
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
