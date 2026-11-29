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


def align_by_geo(path, geo, shape, step: int = 32, margin_m: float = 600.0) -> np.ndarray:
    """Sample a DEM onto an image that has only approximate lat/lon (e.g. OHRC corner coordinates).

    geo(lines, samples) -> (lat, lon) for image pixels. The DEM window under the image (plus a margin) is
    read with rasterio, and every image pixel is mapped through lat/lon -> DEM CRS -> DEM pixel."""
    import rasterio
    from rasterio.warp import transform as warp
    from rasterio.windows import Window, from_bounds
    H, W = shape
    ys = np.minimum(np.arange(0, H + step, step), H - 1).astype(float)
    xs = np.minimum(np.arange(0, W + step, step), W - 1).astype(float)
    gl, gs = np.meshgrid(ys, xs, indexing="ij")
    lat, lon = geo(gl.ravel(), gs.ravel())
    lon = (np.asarray(lon) + 180) % 360 - 180
    with rasterio.open(path) as d:
        X, Y = warp(MOON_GEOG, d.crs, lon.tolist(), np.asarray(lat).tolist())
        X, Y = np.asarray(X), np.asarray(Y)
        w = from_bounds(X.min() - margin_m, Y.min() - margin_m, X.max() + margin_m, Y.max() + margin_m, transform=d.transform)
        w = w.round_offsets().round_lengths().intersection(Window(0, 0, d.width, d.height))
        r = read_raster(path, window=w)
    inv = ~r.transform
    col, row = inv * (X, Y)
    cmap = cv2.resize((np.asarray(col) - 0.5).reshape(gl.shape).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    rmap = cv2.resize((np.asarray(row) - 0.5).reshape(gl.shape).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    src = r.data
    valid = np.isfinite(src).astype(np.float32)
    z = cv2.remap(np.nan_to_num(src, nan=0.0), cmap, rmap, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    v = cv2.remap(valid, cmap, rmap, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    z[v < 0.999] = np.nan
    return z, dict(res_m=r.res_m, cmap=cmap, rmap=rmap, src=src)


def coregister(img: np.ndarray, dem_info: dict, sun_az: float | None, sun_el: float | None, m_per_px: float,
               max_shift_m: float = 150.0, min_gain: float = 0.10):
    """Refine the DEM placement: shift it so a shaded relief of the DEM (lit like the image) best matches the image.

    Searches shifts up to `max_shift_m` with normalised cross-correlation (cv2.matchTemplate) at about DEM
    resolution, for the plausible sun-azimuth conventions. The shift is applied only if it beats the unshifted
    placement by `min_gain`, so a weak match never makes things worse than the label geolocation.
    Returns (dem or None, info)."""
    src, cmap, rmap, dres = dem_info["src"], dem_info["cmap"], dem_info["rmap"], dem_info["res_m"]
    H, W = img.shape
    f = max(1, int(round(dres / m_per_px)))
    h, w = H // f, W // f
    im = cv2.resize(img.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    # image px -> DEM px is close to affine over a scene; fit it and extend it over a padded search area
    ys, xs = np.mgrid[0:H:max(1, H // 16), 0:W:max(1, W // 16)]
    A = np.c_[xs.ravel(), ys.ravel(), np.ones(xs.size)]
    kc = np.linalg.lstsq(A, cmap[ys, xs].ravel(), rcond=None)[0]; kr = np.linalg.lstsq(A, rmap[ys, xs].ravel(), rcond=None)[0]
    P = max(2, int(max_shift_m / (m_per_px * f)))
    gy, gx = np.mgrid[-P:h + P, -P:w + P].astype(np.float32) * f + f / 2
    cm = (kc[0] * gx + kc[1] * gy + kc[2]).astype(np.float32); rm = (kr[0] * gx + kr[1] * gy + kr[2]).astype(np.float32)
    srcf = np.nan_to_num(src, nan=float(np.nanmedian(src)))
    el = max(sun_el if sun_el is not None else 20.0, 5.0)
    tmpl = cv2.GaussianBlur(im, (0, 0), 1.0)
    best = None
    for az in ([sun_az, (360 - sun_az) % 360, (sun_az + 180) % 360, (540 - sun_az) % 360] if sun_az is not None else [0, 90, 180, 270]):
        hs = cv2.GaussianBlur(hillshade(srcf, dres, azimuth=az, altitude=el).astype(np.float32), (0, 0), 0.7)
        big = cv2.remap(hs, cm, rm, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        res = cv2.matchTemplate(big, tmpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if best is None or mx > best[0]:
            best = (mx, loc, float(res[P, P]), az)
    score, (bx, by), zero, az = best
    dx, dy = (bx - P) * f, (by - P) * f           # image px: DEM content must move by (-dx, -dy)
    info = dict(score=round(float(score), 3), score_unshifted=round(zero, 3), shift_px=[int(dx), int(dy)],
                shift_m=round(float(np.hypot(dx, dy) * m_per_px), 1), hillshade_azimuth=round(float(az), 1), applied=False)
    if score - zero < min_gain:
        return None, info
    M = np.float32([[1, 0, dx], [0, 1, dy]])       # image pixel (x, y) shows DEM location (x + dx, y + dy)
    cm2 = cv2.warpAffine(cmap, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    rm2 = cv2.warpAffine(rmap, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    # extrapolate beyond the original map edge with the affine fit
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cm2 = (kc[0] * (xx + dx) + kc[1] * (yy + dy) + kc[2]).astype(np.float32)
    rm2 = (kr[0] * (xx + dx) + kr[1] * (yy + dy) + kr[2]).astype(np.float32)
    valid = np.isfinite(src).astype(np.float32)
    z = cv2.remap(np.nan_to_num(src, nan=0.0), cm2, rm2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    v = cv2.remap(valid, cm2, rm2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    z[v < 0.999] = np.nan
    info["applied"] = True
    return z, info


def dem_for_geolocated(path, img, geo, m_per_px, sun_az=None, sun_el=None):
    """DEM for an image located only by lat/lon (OHRC corners etc.): place by lat/lon, then refine by matching
    the DEM's shaded relief to the image. Returns (dem aligned to img, dem_res_m, note for the user)."""
    dem, info = align_by_geo(path, geo, img.shape)
    if not np.isfinite(dem).any():
        return dem, info["res_m"], "The elevation model does not cover this image."
    refined, ci = coregister(img, info, sun_az, sun_el, m_per_px)
    if refined is not None:
        return refined, info["res_m"], (f"Elevation model placed by the image's corner coordinates, then shifted "
                                         f"{ci['shift_m']:.0f} m to match the terrain shading (match {ci['score_unshifted']:.2f} → {ci['score']:.2f}).")
    return dem, info["res_m"], ("Elevation model placed by the image's corner coordinates (approximate; no clear terrain "
                                "match to refine it), so slopes may be offset by tens of metres.")
