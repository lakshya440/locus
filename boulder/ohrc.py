"""Read full-resolution windows of Chandrayaan-2 OHRC frames straight from Hugging Face.

OHRC .img files are headerless 8-bit rasters (PDS4 "Last Index Fastest": line-major,
12000 samples per line), so a block of lines is one contiguous byte range. We fetch only
that range with an HTTP Range request, instead of downloading the 0.5-1.2 GB file.
Ground sampling distance, sun angles and corner coordinates come from the PDS4 XML label.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import requests
from huggingface_hub import hf_hub_download, hf_hub_url

from .detector import ROOT

REPO = "kallmesid/raw-lunar-ohrc"
CACHE = ROOT / "data" / "ohrc"
CHUNK = 8 * 1024 * 1024


@dataclass
class OhrcLabel:
    product: str
    img_path: str
    lines: int
    samples: int
    m_per_px: float
    sun_elevation_deg: float
    sun_azimuth_deg: float
    start_time: str
    corners: dict  # {upper_left: (lat, lon), ...}

    def to_dict(self):
        return asdict(self)


def read_label(img_path: str) -> OhrcLabel:
    xml = Path(hf_hub_download(REPO, img_path[:-4] + ".xml", repo_type="dataset", local_dir=CACHE)).read_text()
    return parse_label(xml, img_path)


def parse_label(xml: str, img_path: str = "") -> OhrcLabel:
    """Parse a Chandrayaan-2 (ISDA PDS4) image label."""
    def g(tag):
        m = re.search(rf"<isda:{tag}[^>]*>\s*([^<\s]+)\s*<", xml)
        return m.group(1) if m else None

    elems = [int(v) for v in re.findall(r"<elements>(\d+)</elements>", xml)]
    if not re.search(r"<data_type>UnsignedByte</data_type>", xml):
        raise ValueError("only 8-bit (UnsignedByte) PDS4 images are supported")
    if g("pixel_resolution") is None:
        raise ValueError("label has no <isda:pixel_resolution>; enter the resolution manually")
    corners = {}
    refined = xml.split("<isda:Refined_Corner_Coordinates>")[-1]
    for c in ("upper_left", "upper_right", "lower_left", "lower_right"):
        lat = re.search(rf"<isda:{c}_latitude[^>]*>([^<]+)<", refined)
        lon = re.search(rf"<isda:{c}_longitude[^>]*>([^<]+)<", refined)
        if lat and lon:
            corners[c] = (float(lat.group(1)), float(lon.group(1)))
    if len(corners) < 4:
        corners = {}
    fn = re.search(r"<file_name>([^<]+)</file_name>", xml)
    product = Path(img_path).stem if img_path else (Path(fn.group(1)).stem if fn else "pds4_image")
    return OhrcLabel(product=product, img_path=img_path, lines=elems[0], samples=elems[1],
                     m_per_px=float(g("pixel_resolution")),
                     sun_elevation_deg=float(g("sun_elevation")) if g("sun_elevation") else float("nan"),
                     sun_azimuth_deg=float(g("sun_azimuth")) if g("sun_azimuth") else float("nan"),
                     start_time=(re.search(r"<start_date_time>([^<]+)<", xml) or [None, ""])[1], corners=corners)


def read_window(label: OhrcLabel, line0: int, n_lines: int, col0: int = 0, n_cols: int | None = None) -> np.ndarray:
    """Return uint8 array [n_lines, n_cols] at full resolution (cached on disk)."""
    n_cols = n_cols or label.samples
    cache = CACHE / "windows" / f"{label.product}_L{line0}_{n_lines}.npy"
    if cache.exists():
        block = np.load(cache)
    else:
        start = line0 * label.samples
        end = (line0 + n_lines) * label.samples  # exclusive
        url = hf_hub_url(REPO, label.img_path, repo_type="dataset")
        buf = bytearray()
        with requests.Session() as s:
            pos = start
            while pos < end:
                stop = min(pos + CHUNK, end) - 1
                for attempt in range(5):
                    try:
                        r = s.get(url, headers={"Range": f"bytes={pos}-{stop}"}, timeout=120)
                        r.raise_for_status()
                        if r.status_code != 206:
                            raise RuntimeError("server ignored Range request")
                        if len(r.content) != stop - pos + 1:
                            raise IOError("short read")
                        break
                    except (requests.RequestException, IOError) as e:
                        if attempt == 4:
                            raise
                        time.sleep(2 * (attempt + 1))
                buf += r.content; pos = stop + 1
        block = np.frombuffer(bytes(buf), np.uint8).reshape(n_lines, label.samples)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, block)
    return block[:, col0:col0 + n_cols]


def pixel_to_latlon(label: OhrcLabel, line: np.ndarray, sample: np.ndarray):
    """Approximate geolocation by bilinear interpolation of the four corner coordinates
    (adequate for annotation; not a rigorous camera model)."""
    u = np.asarray(sample, float) / (label.samples - 1)
    v = np.asarray(line, float) / (label.lines - 1)
    c = {k: np.array(v_) for k, v_ in label.corners.items()}
    # unwrap longitudes around the upper-left corner
    ref = c["upper_left"][1]
    for k in c:
        c[k][1] = ref + ((c[k][1] - ref + 180) % 360 - 180)
    top = c["upper_left"][None] * (1 - u)[:, None] + c["upper_right"][None] * u[:, None]
    bot = c["lower_left"][None] * (1 - u)[:, None] + c["lower_right"][None] * u[:, None]
    ll = top * (1 - v)[:, None] + bot * v[:, None]
    return ll[:, 0], ll[:, 1] % 360
