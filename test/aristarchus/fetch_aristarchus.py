"""Fetch a co-registered LRO NAC orthophoto + DTM window (Aristarchus crater west rim) through rasterio.

Only the needed rows are read from the PDS server (/vsicurl range requests), not the 0.2-1 GB files.

    .venv/bin/python test/aristarchus/fetch_aristarchus.py
    .venv/bin/python test/aristarchus/fetch_aristarchus.py --row 0.6 --col 0.5 --size 3000

Writes test/aristarchus/images/:
  ARISTARCH10_ortho.tif   8-bit orthophoto GeoTIFF (0.9 m/px, Equirectangular Moon CRS)
  ARISTARCH10_dem.tif     float32 DTM GeoTIFF (3 m/px), same area
  ARISTARCH10_ortho.json  metadata used by the web app's test-image list
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds

BASE = ("https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/NAC_DTM/ARISTARCH10/")
ORTHO = BASE + "NAC_DTM_ARISTARCH10_M1121550615_90CM.IMG"
DTM = ("https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-5-rdr/"
       "LROLRC_2001/DATA/SDP/NAC_DTM/ARISTARCH10/NAC_DTM_ARISTARCH10.TIF")
OUT = Path(__file__).resolve().parent / "images"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", type=float, default=0.825, help="window centre, fraction of orthophoto height")
    ap.add_argument("--col", type=float, default=0.42, help="window centre, fraction of orthophoto width")
    ap.add_argument("--size", type=int, default=3600, help="window edge in orthophoto pixels")
    a = ap.parse_args()
    os.environ.setdefault("GDAL_HTTP_TIMEOUT", "120")
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
    os.environ.setdefault("CPL_VSIL_CURL_CHUNK_SIZE", str(4 << 20))
    try:
        import certifi
        os.environ.setdefault("CURL_CA_BUNDLE", certifi.where())
    except ImportError:
        pass
    OUT.mkdir(parents=True, exist_ok=True)

    with rasterio.open("/vsicurl/" + ORTHO) as o:
        r0 = int(np.clip(a.row * o.height - a.size / 2, 0, o.height - a.size))
        c0 = int(np.clip(a.col * o.width - a.size / 2, 0, o.width - a.size))
        win = Window(c0, r0, a.size, a.size)
        print(f"reading orthophoto window rows {r0}-{r0 + a.size}, cols {c0}-{c0 + a.size} ...", flush=True)
        img = o.read(1, window=win).astype(np.float32)
        tr, crs, res = o.window_transform(win), o.crs, abs(o.transform.a)
        bounds = rasterio.windows.bounds(win, o.transform)
        nod = o.nodata
    valid = img != (nod if nod is not None else 0)
    lo, hi = np.percentile(img[valid], [0.5, 99.5])
    img8 = np.where(valid, np.clip((img - lo) / max(hi - lo, 1) * 254 + 1, 1, 255), 0).astype(np.uint8)
    prof = dict(driver="GTiff", width=a.size, height=a.size, count=1, crs=crs, transform=tr, compress="deflate")
    with rasterio.open(OUT / "ARISTARCH10_ortho.tif", "w", dtype="uint8", nodata=0, **prof) as d:
        d.write(img8, 1)

    with rasterio.open("/vsicurl/" + DTM) as t:
        w = from_bounds(*bounds, transform=t.transform).round_offsets().round_lengths()
        print(f"reading DTM window {w} ...", flush=True)
        dem = t.read(1, window=w).astype(np.float32)
        dem[dem < -1e30] = np.nan
        dtr, dres = t.window_transform(w), abs(t.transform.a)
        dprof = dict(driver="GTiff", width=dem.shape[1], height=dem.shape[0], count=1, crs=t.crs,
                     transform=dtr, compress="deflate", dtype="float32", nodata=np.nan)
    with rasterio.open(OUT / "ARISTARCH10_dem.tif", "w", **dprof) as d:
        d.write(dem, 1)

    meta = dict(product_id="NAC_DTM_ARISTARCH10_M1121550615_90CM", instrument="LRO LROC NAC orthophoto + NAC DTM",
                m_per_px=round(float(res), 4), dem="ARISTARCH10_dem.tif", dem_res_m=round(float(dres), 3),
                elevation_range_m=[round(float(np.nanmin(dem)), 1), round(float(np.nanmax(dem)), 1)],
                window=dict(row0=r0, col0=c0, size=a.size), site="Aristarchus crater, west rim (23.7 N, 48.0 W)",
                source_ortho=ORTHO, source_dtm=DTM)
    (OUT / "ARISTARCH10_ortho.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {OUT}: ortho {a.size}x{a.size} @ {res:.2f} m/px, DTM {dem.shape[1]}x{dem.shape[0]} @ {dres:.1f} m/px, "
          f"relief {np.nanmax(dem) - np.nanmin(dem):.0f} m")


if __name__ == "__main__":
    main()
