# Luna 13 landing site: orbital images

Luna 13 (USSR) soft-landed on **24 December 1966** in Oceanus Procellarum at about
**18.87° N, 62.05° W** (297.95° E).

**Note on history:** no orbiter photographed this site before Luna 13 landed. Soviet landers
of that era were targeted by ballistic trajectory into a broad mare area, not by choosing a
spot from orbital images. The highest-resolution orbital images of the site are from NASA's
**Lunar Reconnaissance Orbiter (LRO) Narrow Angle Camera**, taken from 2009 onwards. Those are
the images collected here.

## Contents

| File | What it is |
|---|---|
| `fetch_luna13.py` | Searches the PDS Orbital Data Explorer for every NAC image covering the site, then downloads a 4096×4096 px window around it (HTTP range requests, so the ~0.5 GB strips are not downloaded in full) |
| `images/<ID>.png` | 8-bit contrast-stretched window from the calibrated NAC CDR |
| `images/<ID>.json` | Metadata: `m_per_px`, sun incidence, date, window offsets, site pixel, source URLs |
| `images/catalog.json` | All 31 NAC images that cover the site, plus the ones downloaded |

## Downloaded images

| Product | Date (UTC) | m/px | Sun incidence |
|---|---|---|---|
| M114362299LC | 2009-12-02 | 0.50 | 62.8° |
| M1494083888LC | 2025-02 | 0.71 | 58.2° |
| M1522172705LC | 2026-01 | 0.71 | 54.3° |
| M1535072321LC | 2026-06 | 0.77 | 36.0° |
| M1471857800RC | 2024-06 | 0.83 | 50.5° |
| M1422626707RC | 2022-11 | 0.97 | 57.5° |

The defaults keep incidence angles between 35° and 75°, because boulders cast visible
shadows in that range. Use `--min-inc/--max-inc/--count/--size` to change the selection.

## Caveats

- The site's pixel position comes from bilinear interpolation of the four footprint corners,
  not a camera model. It can be off by **hundreds of metres**, so the marker positions differ
  between frames. The lander itself is not marked.
- Images are not map-projected. North is roughly up, but each frame keeps its raw orientation.

## Run the hazard pipeline on one

```bash
.venv/bin/python -m boulder.run_scene --name luna13_M114362299LC \
    --image test/luna13/images/M114362299LC.png --m-per-px 0.504
```

Data: LRO LROC NAC CDR (NASA / GSFC / Arizona State University), via PDS ODE
(oderest.rsl.wustl.edu) and the PDS Imaging Node.
