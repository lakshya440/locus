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


def main():
    cfg = json.loads(CONFIG.read_text())
    scenes = []
    for sc in cfg["scenes"]:
        d = ROOT / "outputs" / "scenes" / sc["name"]
        s = json.loads((d / "scene.json").read_text())
        s.update({k: v for k, v in sc.items() if k != "name"})
        s["image"] = jpeg_data_uri(d / "image.jpg", quality=sc.get("jpeg_quality", 80))
        scenes.append(s)
    m = ROOT / "outputs" / "eval" / "metrics.json"
    ev = json.loads(m.read_text()) if m.exists() else None
    if ev:  # keep only what the page shows
        for r in ev["results"].values():
            for sp in ("val", "test"):
                r[sp].pop("per_image", None)
    data = json.dumps(dict(scenes=scenes, eval=ev), separators=(",", ":"))
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", data)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(scenes)} scene(s))")


if __name__ == "__main__":
    main()
