"""Collect LRO NAC orbital images of the Luna 13 landing site.

Luna 13 (USSR) landed on 24 Dec 1966 in Oceanus Procellarum at about
18.87 N, 62.05 W (297.95 E). The landing site was not chosen from orbiter
photos (no orbiter imaged it before the landing), so this script collects the
best orbital images that exist of the site: LRO Narrow Angle Camera (NAC)
frames from 2009 onwards, found through the PDS Orbital Data Explorer.

Each NAC CDR strip is ~0.5 GB, so only a window around the site is fetched
with HTTP range requests. Pixel position of the site comes from bilinear
inversion of the four footprint corners in the LROC index (not a camera model,
so expect an offset of up to a few hundred metres).

    python test/luna13/fetch_luna13.py            # default: 6 images
    python test/luna13/fetch_luna13.py --count 10 --size 4096

Outputs go to test/luna13/images/: <ID>.png (8-bit stretched), <ID>.json
(metadata incl. m_per_px for `python -m boulder.run_scene --image ...`).
"""
from __future__ import annotations

import argparse
import json
import re
import ssl
import time
import urllib.request
from pathlib import Path

import certifi
import numpy as np
from PIL import Image

SITE_LAT, SITE_LON_E = 18.87, 297.95
ODE = "https://oderest.rsl.wustl.edu/live2/"
MIRROR_FROM = "https://pds.lroc.im-ldi.com/data/LRO-L-LROC-3-CDR-V1.0/"
MIRROR_TO = "https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/"
OUT = Path(__file__).resolve().parent / "images"
UA = {"User-Agent": "locus-luna13-fetch/1.0"}
SSL = ssl.create_default_context(cafile=certifi.where())


def http(url: str, rng: tuple[int, int] | None = None, tries: int = 4) -> bytes:
    url = url.replace(MIRROR_FROM, MIRROR_TO)
    hdr = dict(UA)
    if rng:
        hdr["Range"] = f"bytes={rng[0]}-{rng[1] - 1}"
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120, context=SSL) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))
    raise RuntimeError("unreachable")


def query_ode() -> list[dict]:
    q = (f"{ODE}?query=product&results=fmp&output=JSON&target=moon&ihid=LRO&iid=LROC&pt=CDRNAC4"
         f"&minlat={SITE_LAT - .01}&maxlat={SITE_LAT + .01}"
         f"&westlon={SITE_LON_E - .01}&eastlon={SITE_LON_E + .01}&limit=500")
    res = json.loads(http(q))["ODEResults"]
    ps = res.get("Products", {})
    ps = ps.get("Product", []) if isinstance(ps, dict) else []
    return ps if isinstance(ps, list) else [ps]


def corners(p: dict) -> dict[str, tuple[float, float]]:
    """UR, LR, LL, UL (lat, lon_e) from the LROC index record ('upper' = first line)."""
    rec = next(n for n in p["ODE_notes"]["ODE_note"] if n.startswith('"LROLRC'))
    f = [x.strip().strip('"') for x in rec.split(",")]
    # record ends: CENTER_LAT, CENTER_LON, UR, LR, LL, UL (lat, lon), 2 numbers, 2 strings
    c = [float(x) for x in f[-14:-4]]
    return {"UR": (c[2], c[3]), "LR": (c[4], c[5]), "LL": (c[6], c[7]), "UL": (c[8], c[9])}


def site_pixel(cn, lines: int, samples: int) -> tuple[float, float]:
    """Invert bilinear corner interpolation -> (line, sample) of the site."""
    def f(u, v):  # u = sample fraction (left->right), v = line fraction (top->bottom)
        top = np.add(np.multiply(cn["UL"], 1 - u), np.multiply(cn["UR"], u))
        bot = np.add(np.multiply(cn["LL"], 1 - u), np.multiply(cn["LR"], u))
        return top * (1 - v) + bot * v
    u, v = 0.5, 0.5
    target = np.array([SITE_LAT, SITE_LON_E])
    for _ in range(50):  # Newton iterations
        e = f(u, v) - target
        h = 1e-6
        J = np.column_stack([(f(u + h, v) - f(u, v)) / h, (f(u, v + h) - f(u, v)) / h])
        du, dv = np.linalg.solve(J, e)
        u, v = u - du, v - dv
    return v * lines, u * samples


def parse_label(xml: str) -> dict:
    arr = xml[xml.index("<Array_2D_Image>"):]
    def tag(t, s=arr):
        return re.search(rf"<{t}[^>]*>([^<]+)</{t}>", s).group(1).strip()
    lines, samples = [int(x) for x in re.findall(r"<elements>(\d+)</elements>", arr)[:2]]
    return {"offset": int(tag("offset")), "lines": lines, "samples": samples,
            "dtype": tag("data_type"), "scale": float(tag("scaling_factor"))}


def fetch(p: dict, size: int) -> dict | None:
    pid = p["Product_name"].removesuffix(".IMG")
    files = {f["FileName"].upper(): f["URL"] for f in p["Product_files"]["Product_file"]}
    lab = parse_label(http(files[f"{pid}.XML"]).decode())
    if lab["dtype"] != "SignedLSB2":
        print(f"  skip {pid}: unexpected {lab['dtype']}")
        return None
    L, S = lab["lines"], lab["samples"]
    line, samp = site_pixel(corners(p), L, S)
    if not (0 <= line < L and 0 <= samp < S):
        print(f"  skip {pid}: site outside frame")
        return None
    l0 = int(np.clip(line - size / 2, 0, max(0, L - size)))
    l1 = min(L, l0 + size)
    s0 = int(np.clip(samp - size / 2, 0, max(0, S - size)))
    s1 = min(S, s0 + size)
    row = S * 2
    raw = http(files[f"{pid}.IMG"], (lab["offset"] + l0 * row, lab["offset"] + l1 * row))
    a = np.frombuffer(raw, "<i2").reshape(l1 - l0, S)[:, s0:s1].astype(np.float32)
    valid = a > -32000  # special/null values are large negatives
    lo, hi = np.percentile(a[valid], [0.5, 99.5]) if valid.any() else (0, 1)
    img = (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    img[~valid] = 0
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(OUT / f"{pid}.png", optimize=True)
    meta = {
        "product_id": pid,
        "instrument": "LRO LROC NAC (CDR, calibrated I/F)",
        "observed_utc": p["UTC_start_time"],
        "m_per_px": float(p["Map_resolution"]),
        "incidence_deg": float(p["Incidence_angle"]),
        "emission_deg": float(p["Emission_angle"]),
        "phase_deg": float(p["Phase_angle"]),
        "window": {"line0": l0, "line1": l1, "sample0": s0, "sample1": s1,
                   "full_lines": L, "full_samples": S},
        "site_pixel_in_window": {"x": round(samp - s0, 1), "y": round(line - l0, 1)},
        "site": {"lat": SITE_LAT, "lon_e": SITE_LON_E},
        "footprint_corners_lat_lon_e": corners(p),
        "geolocation_note": "bilinear from index corners, not a camera model; error can be 100s of m",
        "source_img": files[f"{pid}.IMG"],
        "source_label": files[f"{pid}.XML"],
        "ode_page": p.get("ProductURL"),
    }
    (OUT / f"{pid}.json").write_text(json.dumps(meta, indent=2))
    print(f"  saved {pid}: {s1 - s0}x{l1 - l0} px, {meta['m_per_px']} m/px, inc {meta['incidence_deg']}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--size", type=int, default=4096, help="window edge in pixels")
    ap.add_argument("--min-inc", type=float, default=35, help="low sun = visible boulder shadows")
    ap.add_argument("--max-inc", type=float, default=75)
    a = ap.parse_args()

    ps = query_ode()
    print(f"ODE: {len(ps)} NAC images cover Luna 13 site")
    ok = [p for p in ps if a.min_inc <= float(p["Incidence_angle"]) <= a.max_inc]
    ok.sort(key=lambda p: float(p["Map_resolution"]))
    catalog = []
    for p in ok:
        if len(catalog) >= a.count:
            break
        print(f"- {p['Product_name']}")
        m = fetch(p, a.size)
        if m:
            catalog.append(m)
    allrows = [{"product_id": p["Product_name"].removesuffix(".IMG"), "utc": p["UTC_start_time"],
                "m_per_px": float(p["Map_resolution"]), "incidence_deg": float(p["Incidence_angle"]),
                "ode_page": p.get("ProductURL")} for p in ps]
    (OUT / "catalog.json").write_text(json.dumps(
        {"site": {"name": "Luna 13", "lat": SITE_LAT, "lon_e": SITE_LON_E, "landed": "1966-12-24"},
         "downloaded": catalog, "all_covering_nac_images": sorted(allrows, key=lambda r: r["utc"])},
        indent=2))
    print(f"done: {len(catalog)} images in {OUT}")


if __name__ == "__main__":
    main()
