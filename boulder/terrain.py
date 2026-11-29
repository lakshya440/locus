"""Terrain layers from a DEM and the image: slope, shadow, hillshade, plus GeoTIFF I/O via rasterio.

  read_raster(path)            any GeoTIFF / PDS raster GDAL can open (LROC NAC DTM + orthophoto,
                               Chandrayaan-2 TMC DTM / ortho, plain GeoTIFF). Nodata -> NaN.
  align(src, ref)              resample a raster onto another raster's grid (rasterio.warp.reproject).
  normalize(dem)               robust 0..1 scaling for display.
  slope_deg(dem, res_m)        OpenCV Sobel gradients -> slope in degrees.
  shadow_mask(img)             intensity threshold (fraction of the median brightness) + speckle clean-up.
  hillshade(dem, res_m)        shaded relief, used as the picture when only a DEM is given.
  terrain_layers(...)          everything above, pooled onto a coarse "terrain grid" that both the
                               Python hazard map and the browser use.

Slope on a DEM resampled to the image grid is only as detailed as the DEM itself (NAC DTMs are
typically 2-5 m/px), so slopes over distances shorter than ~2 DEM pixels are not resolved.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MOON_GEOG = ('GEOGCS["GCS_Moon",DATUM["D_Moon",SPHEROID["Moon",1737400,0]],'
             'PRIMEM["Reference_Meridian",0],UNIT["degree",0.0174532925199433]]')
SLOPE_SCALE = 0.25          # degrees per unit when slope is stored as uint8 (max 63.75 deg)


@dataclass
class Raster:
    data: np.ndarray            # 2-D float32, NaN where nodata
    transform: object | None    # affine.Affine, or None for plain images
    crs: object | None
    res_m: float | None         # pixel size in metres when the CRS is projected in metres

    @property
    def shape(self):
        return self.data.shape


def read_raster(path, window=None, band: int = 1) -> Raster:
    import rasterio
    with rasterio.open(path) as d:
        a = d.read(band, window=window).astype(np.float32)
        nod = d.nodata
        if nod is not None:
            a[a == np.float32(nod)] = np.nan
        a[a < -1e30] = np.nan     # LROC DTM nodata is -3.4e38 even when not declared
        tr = d.window_transform(window) if window is not None else d.transform
        crs = d.crs
        res = None
        if crs is not None and crs.is_projected:
            res = round(float(abs(tr.a)) * (crs.linear_units_factor[1] if hasattr(crs, "linear_units_factor") else 1.0), 6)
        return Raster(a, tr if crs is not None else None, crs, res)


def is_dem(path) -> bool:
    """Heuristic: a single-band float raster is treated as an elevation model."""
    import rasterio
    try:
        with rasterio.open(path) as d:
            return d.count == 1 and np.dtype(d.dtypes[0]).kind == "f"
    except Exception:
        return False


def align(src: Raster, ref: Raster, shape=None) -> np.ndarray:
    """src resampled onto ref's grid (bilinear). Falls back to a plain resize when either lacks a CRS."""
    shape = shape or ref.shape
    if src.crs is None or ref.crs is None or src.transform is None or ref.transform is None:
        a = np.nan_to_num(src.data, nan=np.nanmedian(src.data))
        return cv2.resize(a, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    from rasterio.warp import Resampling, reproject
    out = np.full(shape, np.nan, np.float32)
    reproject(src.data, out, src_transform=src.transform, src_crs=src.crs, dst_transform=ref.transform,
              dst_crs=ref.crs, src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return out


def pixel_to_latlon_fn(transform, crs):
    """geo(lines, samples) -> (lat, lon 0..360) for a georeferenced raster, or None."""
    if transform is None or crs is None:
        return None
    from rasterio.warp import transform as warp

    def geo(lines, samples):
        lines = np.asarray(lines, float); samples = np.asarray(samples, float)
        xs = transform.c + transform.a * (samples + 0.5) + transform.b * (lines + 0.5)
        ys = transform.f + transform.d * (samples + 0.5) + transform.e * (lines + 0.5)
        if crs.is_geographic:
            lon, lat = xs, ys
        else:
            lon, lat = warp(crs, MOON_GEOG, xs.ravel().tolist(), ys.ravel().tolist())
            lon, lat = np.asarray(lon).reshape(xs.shape), np.asarray(lat).reshape(ys.shape)
        return lat, np.mod(lon, 360)
    return geo


def _fill_nan(a: np.ndarray) -> np.ndarray:
    m = ~np.isfinite(a)
    if not m.any():
        return a
    if m.all():
        return np.zeros_like(a)
    b = a.copy(); b[m] = np.nanmedian(a)
    return b


def normalize(dem: np.ndarray) -> np.ndarray:
    lo, hi = np.nanpercentile(dem, [1, 99]) if np.isfinite(dem).any() else (0, 1)
    return np.clip((dem - lo) / max(hi - lo, 1e-6), 0, 1)


def slope_deg(dem: np.ndarray, res_m: float) -> np.ndarray:
    """Slope (degrees) from 3x3 Sobel gradients; NaN where the DEM has no data."""
    z = _fill_nan(dem.astype(np.float32))
    gx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * res_m)
    gy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * res_m)
    s = np.degrees(np.arctan(np.hypot(gx, gy)))
    s[~np.isfinite(dem)] = np.nan
    return s


def hillshade(dem: np.ndarray, res_m: float, azimuth=315.0, altitude=35.0) -> np.ndarray:
    z = _fill_nan(dem.astype(np.float32))
    gx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * res_m)
    gy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * res_m)
    slope = np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(360 - azimuth + 90), np.radians(altitude)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return (np.clip(hs, 0, 1) * 255).astype(np.uint8)


def shadow_mask(img: np.ndarray, frac: float = 0.45, floor: int = 6, min_px: int = 4, window: int = 81):
    """Shadow = pixels much darker than their surroundings: <= `frac` x the local mean brightness
    (Gaussian window ~`window` px) and also below 0.7 x the scene median. The local test stops darker
    mare / bright highland albedo from being mistaken for shadow; lunar shadows are near-black next to
    lit regolith. Specks are removed with a 3x3 opening. Returns (bool mask, global threshold)."""
    valid = img > 0
    med = float(np.median(img[valid])) if valid.any() else 128.0
    f = img.astype(np.float32)
    k = window | 1
    local = cv2.GaussianBlur(f, (k, k), 0)
    thr = max(floor, 0.7 * med)
    m = (valid & (f <= np.maximum(floor, frac * local)) & (f <= thr)).astype(np.uint8)
    if min_px > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return m.astype(bool), thr


def _pool(a: np.ndarray, f: float, out_shape, mode: str) -> np.ndarray:
    """Down-sample by factor f onto out_shape: 'max' (dilate then sample) or 'mean' (area average)."""
    a = np.nan_to_num(a, nan=0.0).astype(np.float32)
    if mode == "max" and f > 1:
        k = int(np.ceil(f)) | 1
        a = cv2.dilate(a, np.ones((k, k), np.uint8))
        return cv2.resize(a, (out_shape[1], out_shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(a, (out_shape[1], out_shape[0]), interpolation=cv2.INTER_AREA)


def terrain_layers(img: np.ndarray, m_per_px: float, dem: np.ndarray | None = None,
                   dem_res_m: float | None = None, max_side: int = 1024, shadow_frac: float = 0.45) -> dict:
    """Shadow (always) and slope/DEM (when given), pooled onto a terrain grid of <= max_side px.

    dem must already be aligned to img (same shape). Returns float arrays on the terrain grid plus
    full-resolution masks for the visual products."""
    H, W = img.shape
    t_res = max(m_per_px, max(H, W) * m_per_px / max_side)
    f = t_res / m_per_px
    th, tw = max(1, int(round(H / f))), max(1, int(round(W / f)))
    shadow, thr = shadow_mask(img, frac=shadow_frac)
    out = dict(res_m=t_res, shape=(th, tw), shadow_full=shadow, shadow_thr=thr,
               shadow=_pool(shadow.astype(np.float32), f, (th, tw), "mean"))
    if dem is not None:
        s = slope_deg(dem, m_per_px)
        if dem_res_m and dem_res_m > 2 * m_per_px:   # smooth away the faceting of an up-sampled DEM
            k = int(round(dem_res_m / m_per_px)) | 1
            s = cv2.GaussianBlur(np.nan_to_num(s, nan=0.0), (k, k), 0)
            s[~np.isfinite(dem)] = np.nan
        out.update(slope_full=s, slope=_pool(s, f, (th, tw), "max"),
                   dem=_pool(np.where(np.isfinite(dem), dem, np.nanmedian(dem)), f, (th, tw), "mean"),
                   dem_valid=_pool(np.isfinite(dem).astype(np.float32), f, (th, tw), "mean") > 0.5)
    return out


def save_layers(t: dict, out_dir: Path) -> dict:
    """Write the terrain grid as small PNGs the viewer reads back; return the scene.json entry."""
    from PIL import Image
    out_dir = Path(out_dir)
    th, tw = t["shape"]
    Image.fromarray(np.round(np.clip(t["shadow"], 0, 1) * 255).astype(np.uint8)).save(out_dir / "shadow.png")  # round, as quantize_terrain
    meta = dict(res_m=float(t["res_m"]), w=tw, h=th, shadow="shadow.png",
                shadow_thr=round(float(t["shadow_thr"]), 1),
                shadow_pct=round(float(t["shadow_full"].mean() * 100), 2))
    if "slope" in t:
        s8 = np.clip(np.round(np.nan_to_num(t["slope"]) / SLOPE_SCALE), 0, 255).astype(np.uint8)
        Image.fromarray(s8).save(out_dir / "slope.png")
        d = t["dem"]; lo, hi = float(np.min(d)), float(np.max(d))
        q = np.round((d - lo) / max(hi - lo, 1e-6) * 65535).astype(np.uint16)
        rgb = np.zeros((th, tw, 3), np.uint8); rgb[..., 0] = q >> 8; rgb[..., 1] = q & 255
        rgb[..., 2] = np.where(t["dem_valid"], 255, 0)
        Image.fromarray(rgb).save(out_dir / "dem.png")
        sf = t["slope_full"]
        meta.update(slope="slope.png", slope_scale=SLOPE_SCALE, dem="dem.png", dem_min=round(lo, 2), dem_max=round(hi, 2),
                    slope_max=round(float(np.nanmax(sf)), 1), slope_mean=round(float(np.nanmean(sf)), 2),
                    steep_pct_10=round(float(np.nanmean(sf >= 10) * 100), 2))
    return meta
