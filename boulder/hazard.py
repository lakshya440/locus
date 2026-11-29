"""Boulder sizing (pixels -> metres) and landing/traverse hazard mapping.

Hazard rules (all thresholds adjustable; the interactive viewer re-implements the same logic
in JavaScript so it can be tuned live):

  For every grid cell of side ``cell_m`` metres we consider the boulders (with detection
  confidence >= ``conf_thr``) whose centre lies within ``footprint_m`` of the cell centre
  (the lander/rover footprint radius), and compute
    * max_d   - largest boulder diameter (m)
    * density - boulders per 100 m^2 inside the footprint disc
    * cfa     - cumulative fractional area covered by boulders (0..1)
  A cell is UNSAFE  if max_d >= d_unsafe  or density >= dens_unsafe
            CAUTION if max_d >= d_caution or density >= dens_caution
            SAFE    otherwise.

  Terrain terms (when available) raise the class further:
    * slope    - steepest DEM slope (deg) in the cell:   >= slope_caution / >= slope_unsafe (10 deg)
    * shadow   - fraction of the cell in shadow:         >= shadow_caution / >= shadow_unsafe
    * craters  - cell centre inside a detected crater of diameter >= crater_caution_m / crater_unsafe_m
  Slope and shadow are read from the coarse terrain grid (terrain.py) quantised exactly as the
  browser sees it (slope in 0.25 deg steps, shadow in 1/255 steps), so both give the same map.

Size: diameter = mean(box width, box height) * m_per_px, i.e. the same convention used when
scoring the detector against expert labels. In low-sun images the box includes some shadow, so
this is an upper-ish estimate of the true diameter.
Note: at 0.26 m/px the smallest reliably detectable boulder is ~1 m (4 px); smaller hazards
are invisible to any detector at this resolution and are NOT represented in the map.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

SAFE, CAUTION, UNSAFE = 0, 1, 2


@dataclass
class HazardParams:
    conf_thr: float = 0.5
    cell_m: float = 5.0
    footprint_m: float = 5.0       # radius considered around each cell centre
    d_caution: float = 1.0         # m
    d_unsafe: float = 2.0          # m
    dens_caution: float = 1.0      # boulders / 100 m^2
    dens_unsafe: float = 3.0       # boulders / 100 m^2
    slope_caution: float = 6.0     # deg
    slope_unsafe: float = 10.0     # deg
    shadow_caution: float = 0.3    # fraction of cell in shadow
    shadow_unsafe: float = 0.7
    crater_conf: float = 0.54     # chosen on the crater validation split (outputs/eval/craters.json)
    crater_caution_m: float = 5.0  # cell inside a crater at least this wide
    crater_unsafe_m: float = 30.0

    def to_dict(self):
        return asdict(self)


def boulder_table(boxes: np.ndarray, scores: np.ndarray, m_per_px: float) -> dict:
    """Per-boulder position (px) and size (m)."""
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    return dict(
        x=(boxes[:, 0] + boxes[:, 2]) / 2, y=(boxes[:, 1] + boxes[:, 3]) / 2,
        w_px=w, h_px=h,
        diameter_m=(w + h) / 2 * m_per_px,
        score=scores,
    )


def _cell_reduce(a: np.ndarray, rows: int, cols: int, cell_m: float, res_m: float, op: str) -> np.ndarray:
    """Max or mean of terrain-grid pixels under each hazard cell (same index rule as the viewer)."""
    th, tw = a.shape
    r0 = np.minimum((np.arange(rows) * cell_m / res_m).astype(int), th - 1)
    c0 = np.minimum((np.arange(cols) * cell_m / res_m).astype(int), tw - 1)
    if op == "max":
        return np.maximum.reduceat(np.maximum.reduceat(a, r0, axis=0), c0, axis=1)
    # reduceat spans [start_i, start_{i+1}); a repeated start (cell smaller than a terrain pixel)
    # yields that single pixel, and the last cell runs to the edge of the grid.
    s = np.add.reduceat(np.add.reduceat(a, r0, axis=0), c0, axis=1)
    nr = np.diff(np.append(r0, th)); nc = np.diff(np.append(c0, tw))
    nr = np.where(nr <= 0, 1, nr); nc = np.where(nc <= 0, 1, nc)
    return s / (nr[:, None] * nc[None, :])


def quantize_terrain(t: dict) -> dict:
    """Terrain grid values exactly as stored in slope.png / shadow.png."""
    from .terrain import SLOPE_SCALE
    q = dict(res_m=float(t["res_m"]), shadow=np.round(np.clip(t["shadow"], 0, 1) * 255) / 255)
    if "slope" in t:
        q["slope"] = np.clip(np.round(np.nan_to_num(t["slope"]) / SLOPE_SCALE), 0, 255) * SLOPE_SCALE
    return q


def hazard_grid(tab: dict, height_px: int, width_px: int, m_per_px: float, p: HazardParams,
                terrain: dict | None = None, craters: dict | None = None):
    """Return dict of 2-D arrays (rows x cols): cls, max_d, density, cfa, count (+ slope, shadow, crater_d)."""
    cell_px = p.cell_m / m_per_px
    rows = int(np.ceil(height_px / cell_px)); cols = int(np.ceil(width_px / cell_px))
    keep = tab["score"] >= p.conf_thr
    bx = tab["x"][keep] * m_per_px; by = tab["y"][keep] * m_per_px; d = tab["diameter_m"][keep]

    max_d = np.zeros((rows, cols)); count = np.zeros((rows, cols)); area = np.zeros((rows, cols))
    R = p.footprint_m
    reach = int(np.ceil(R / p.cell_m)) + 1
    for xi, yi, di in zip(bx, by, d):
        c0 = int(xi // p.cell_m); r0 = int(yi // p.cell_m)
        for r in range(max(0, r0 - reach), min(rows, r0 + reach + 1)):
            cy = (r + 0.5) * p.cell_m
            for c in range(max(0, c0 - reach), min(cols, c0 + reach + 1)):
                cx = (c + 0.5) * p.cell_m
                # boulder counts if any part of it is inside the footprint disc
                if (xi - cx) ** 2 + (yi - cy) ** 2 <= (R + di / 2) ** 2:
                    count[r, c] += 1
                    area[r, c] += np.pi * di ** 2 / 4
                    if di > max_d[r, c]:
                        max_d[r, c] = di
    disc = np.pi * R ** 2
    density = count / disc * 100.0
    cfa = np.minimum(area / disc, 1.0)
    cau = (max_d >= p.d_caution) | (density >= p.dens_caution)
    uns = (max_d >= p.d_unsafe) | (density >= p.dens_unsafe)
    out = dict(max_d=max_d, density=density, cfa=cfa, count=count, cell_px=cell_px)
    if terrain is not None:
        q = quantize_terrain(terrain)
        sh = _cell_reduce(q["shadow"], rows, cols, p.cell_m, q["res_m"], "mean")
        cau |= sh >= p.shadow_caution; uns |= sh >= p.shadow_unsafe; out["shadow"] = sh
        if "slope" in q:
            sl = _cell_reduce(q["slope"], rows, cols, p.cell_m, q["res_m"], "max")
            cau |= sl >= p.slope_caution; uns |= sl >= p.slope_unsafe; out["slope"] = sl
    if craters is not None and len(craters["x"]):
        cd = np.zeros((rows, cols))
        cy = (np.arange(rows) + 0.5) * p.cell_m; cx = (np.arange(cols) + 0.5) * p.cell_m
        for x, y, d, s in zip(craters["x"] * m_per_px, craters["y"] * m_per_px, craters["diameter_m"], craters["score"]):
            if s < p.crater_conf or d < p.crater_caution_m:
                continue
            r2 = (d / 2) ** 2
            ri = np.nonzero(np.abs(cy - y) <= d / 2)[0]; ci = np.nonzero(np.abs(cx - x) <= d / 2)[0]
            if not len(ri) or not len(ci):
                continue
            inside = (cy[ri, None] - y) ** 2 + (cx[None, ci] - x) ** 2 <= r2
            blk = cd[np.ix_(ri, ci)]; cd[np.ix_(ri, ci)] = np.where(inside, np.maximum(blk, d), blk)
        cau |= cd >= p.crater_caution_m; uns |= cd >= p.crater_unsafe_m; out["crater_d"] = cd
    cls = np.full((rows, cols), SAFE, np.uint8)
    cls[cau] = CAUTION; cls[uns] = UNSAFE
    out["cls"] = cls
    return out


def summary(grid: dict) -> dict:
    c = grid["cls"]; n = c.size
    out = dict(safe_pct=float((c == SAFE).sum() / n * 100), caution_pct=float((c == CAUTION).sum() / n * 100),
               unsafe_pct=float((c == UNSAFE).sum() / n * 100), cells=int(n))
    if "slope" in grid:
        out["max_cell_slope_deg"] = float(grid["slope"].max())
    if "shadow" in grid:
        out["shadow_pct"] = float(grid["shadow"].mean() * 100)
    if "crater_d" in grid:
        out["crater_cells_pct"] = float((grid["crater_d"] > 0).mean() * 100)
    return out
