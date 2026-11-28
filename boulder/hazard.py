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


def hazard_grid(tab: dict, height_px: int, width_px: int, m_per_px: float, p: HazardParams):
    """Return dict of 2-D arrays (rows x cols): cls, max_d, density, cfa, count."""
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
    cls = np.full((rows, cols), SAFE, np.uint8)
    cls[(max_d >= p.d_caution) | (density >= p.dens_caution)] = CAUTION
    cls[(max_d >= p.d_unsafe) | (density >= p.dens_unsafe)] = UNSAFE
    return dict(cls=cls, max_d=max_d, density=density, cfa=cfa, count=count, cell_px=cell_px)


def summary(grid: dict) -> dict:
    c = grid["cls"]; n = c.size
    return dict(safe_pct=float((c == SAFE).sum() / n * 100), caution_pct=float((c == CAUTION).sum() / n * 100),
                unsafe_pct=float((c == UNSAFE).sum() / n * 100), cells=int(n))
