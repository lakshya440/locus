"""Bundle analysed scenes + evaluation metrics into one self-contained viewer HTML.

  python -m boulder.build_viewer            -> outputs/viewer/index.html

Scene order, titles and optional markers come from viewer/scenes.json.
"""
from __future__ import annotations

import base64
import io
import json

from PIL import Image

from .detector import ROOT

TEMPLATE = ROOT / "viewer" / "template.html"
CONFIG = ROOT / "viewer" / "scenes.json"
OUT = ROOT / "outputs" / "viewer" / "index.html"


def jpeg_data_uri(path, quality=80, max_side=None):
    im = Image.open(path).convert("L")
    if max_side and max(im.size) > max_side:
        im = im.resize((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=quality, optimize=True, progressive=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def file_data_uri(path, mime):
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


def color_data_uri(path, quality=82, max_side=1400):
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=quality, optimize=True, progressive=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def landing_assets() -> dict:
    """Landing-page images from resources/ as data URIs (a globe video is not embedded)."""
    from .server import ASSETS, RESOURCES
    sizes = {"moon": 2048, "stars": 720}
    return {k: color_data_uri(RESOURCES / f, max_side=sizes.get(k, 1400))
            for k, f in ASSETS.items() if (RESOURCES / f).is_file()}


def main():
    cfg = json.loads(CONFIG.read_text())
    scenes = []
    for sc in cfg["scenes"]:
        d = ROOT / "outputs" / "scenes" / sc["name"]
        s = json.loads((d / "scene.json").read_text())
        s.update({k: v for k, v in sc.items() if k != "name"})
        s["image"] = jpeg_data_uri(d / "image.jpg", quality=sc.get("jpeg_quality", 80))
        t = s.get("terrain")
        if t:   # terrain grid PNGs must stay lossless (they carry slope / shadow / elevation values)
            s["terrain"] = dict(t, **{k: file_data_uri(d / t[k], "image/png") for k in ("slope", "shadow", "dem")
                                      if t.get(k) and (d / t[k]).exists()})
        if s.get("layers"):
            s["layers"] = {k: (file_data_uri(d / v, "image/jpeg") if v and (d / v).exists() else None)
                           for k, v in s["layers"].items()}
        scenes.append(s)
    m = ROOT / "outputs" / "eval" / "metrics.json"
    ev = json.loads(m.read_text()) if m.exists() else None
    if ev:  # keep only what the page shows
        for r in ev["results"].values():
            for sp in ("val", "test"):
                r[sp].pop("per_image", None)
    ce = ROOT / "outputs" / "eval" / "craters.json"
    ce = json.loads(ce.read_text()) if ce.exists() else None
    data = json.dumps(dict(scenes=scenes, eval=ev, crater_eval=ce, assets=landing_assets()), separators=(",", ":"))
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", data)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(scenes)} scene(s))")


if __name__ == "__main__":
    main()
