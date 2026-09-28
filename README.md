# UMBRA

**Urban Microclimate Budgeting & Risk Atlas** — turns free satellite imagery
into a costed, population-weighted urban cooling plan.

Built for **NOVA 2026, Track C** (Space & DeepTech × Sustainable Innovation ×
AI for Humanity).

---

## The problem

Extreme heat is the deadliest climate hazard in South Asia and the Gulf, and
the people most exposed to it — outdoor labourers, street vendors, residents of
informal settlements — are the people least visible in the data cities plan
with.

Heat maps already exist. They tell a municipality where it is hot. They do not
tell it **where to spend**. A city with a cooling budget and a thermal map still
has no way to compare planting trees on one street against coating roofs on
another, and no way to say which choice protects more people per rupee.

UMBRA closes that gap. It is not a heat map with an opinion; it is an
optimiser whose objective is human heat exposure and whose constraint is money.

## What it does

1. **Observes.** Landsat 8/9 Collection-2 Level-2 surface temperature and
   Sentinel-2 L2A optical bands, pulled from public STAC catalogs, reduced to
   vegetation, built-up, albedo and water indices on ~100 m H3 hexagons.
2. **Learns.** A monotone-constrained gradient-boosted surrogate maps urban
   surface morphology to land surface temperature. Because it is learned, it
   answers counterfactuals: *what would this block's temperature be if canopy
   cover tripled?*
3. **Weights by people.** Surface temperature becomes a WBGT occupational
   heat-stress index, then is weighted by residents and — at 3.2× — by outdoor
   workers, who accumulate far more exposure-hours in peak heat.
4. **Optimises.** Given a budget, a greedy knapsack over every
   (cell, intervention) pair maximises **person-degrees of WBGT relief** —
   degrees of heat stress removed × the exposed people standing in it, counted
   only above the occupational caution threshold.
5. **Delivers a plan.** A ranked, costed list of projects on a map, re-ranked
   live as the budget changes.

## Results

Validated on the study areas below. The surrogate is scored on a **spatial
block holdout**, not a random split — neighbouring hexagons are strongly
correlated and a random split leaks badly, flattering the score.

| Study area | Cells | MAE | RMSE | R² | Baseline MAE |
|---|---|---|---|---|---|
| Mysuru, India | 2,279 | **0.84 °C** | 1.11 °C | 0.869 | 2.45 °C |
| Dubai, UAE | 4,079 | **0.87 °C** | 1.14 °C | 0.867 | 2.48 °C |

Mysuru, at a ₹4 crore capital budget:

```
committed             ₹3.99 cr across 15 cells
people reached        63,767 (exposure weighted)
relief                92,617 person-degrees WBGT
mean cooling          1.38 °C WBGT per treated cell
portfolio             11 canopy · 3 shade · 1 cool roof
```

The marginal-return curve shows where the money stops working:

```
₹1 cr   ->   4 cells,    24,436 person-degrees
₹2 cr   ->   8 cells,    48,192
₹4 cr   ->  15 cells,    92,617
₹8 cr   ->  28 cells,   172,806
₹16 cr  ->  56 cells,   301,389
```

## Quick start

```bash
git clone <this repo> && cd umbra
pip install -e ".[dev]"

umbra cities                       # list study areas
umbra run --city mysuru            # pipeline + model report
umbra plan --city mysuru --budget 40000000 --curve
umbra serve                        # map UI at http://127.0.0.1:8000
```

Everything above runs **offline**, against a synthetic city (see below). To use
real imagery:

```bash
pip install -e ".[satellite]"
umbra run --city mysuru --satellite
```

Export a standalone, server-free build for sharing or submission:

```bash
python scripts/export_static.py --city mysuru --city dubai --out dist/index.html
```

## About the synthetic surface

The demo defaults to a generated city rather than downloaded imagery, and the
UI says so in its header — `synthetic surface` — on every screen. This is
deliberate and it is disclosed, not hidden.

The generator is not a shortcut around the modelling problem. It includes a
**latent anthropogenic heat field** (traffic, air-conditioning exhaust,
industry) that is spatially correlated at roughly half a kilometre and is
*never* exposed to the model as a feature. Without it the surrogate would be
recovering a function it had been handed in closed form, and the reported MAE
would be meaningless. With it, the model faces genuine irreducible uncertainty
that survives both H3 aggregation and spatial-block validation — which is why
the error lands at 0.84 °C rather than at 0.02 °C.

The satellite path (`umbra/fetch.py`) is real, complete code against the same
schema. Swapping between them changes one flag and nothing downstream.

## What is honest about this, and what is not yet

Stated plainly, because a planning tool that oversells itself is worse than no
tool:

- **LST is not air temperature.** The linear transfer in `config.py` is a
  placeholder. It must be calibrated against local weather stations before any
  operational claim.
- **Intervention costs are order-of-magnitude.** Replace with municipal
  schedule-of-rates.
- **Cooling magnitudes are learned, not asserted** — that part is a genuine
  strength — but they are learned from *cross-sectional* variation. A block
  that is cool because it is leafy is evidence, not proof, that making a hot
  block leafy will cool it. Before-and-after imagery of completed projects is
  the right validation, and is the roadmap's first item.
- **Greedy, not optimal.** Within (1 − 1/e) of optimal for this objective, and
  it runs in milliseconds so the budget slider stays live. An exact ILP is
  worth it for a final report, not for an interactive tool.
- **Stacking is disallowed.** One treatment per cell, because the surrogate is
  not trained to represent diminishing returns from combined interventions. The
  plan therefore under-claims rather than over-claims.

## Layout

```
src/umbra/
  config.py     study areas, intervention catalogue, every physical constant
  fetch.py      STAC acquisition (optional deps)
  synth.py      offline city generator with a latent heat field
  features.py   spectral indices, H3 aggregation, GeoJSON
  model.py      monotone LightGBM surrogate + counterfactuals
  risk.py       LST -> air temp -> WBGT -> exposure-weighted risk
  optimize.py   candidate scoring, budget knapsack, marginal curve
  pipeline.py   orchestration
  api.py        FastAPI + static host
  cli.py        umbra run / plan / serve / cities
web/index.html  MapLibre client (live API or standalone bundle)
scripts/        static export
tests/          18 tests, each guarding a claim the pitch makes
```

## Data sources

| Layer | Source | Licence |
|---|---|---|
| Surface temperature | Landsat 8/9 C2 L2 (`ST_B10`) | Public domain (USGS) |
| Optical bands | Sentinel-2 L2A | Copernicus open licence |
| Catalog access | Microsoft Planetary Computer / Copernicus Data Space / Earth Search | Free |
| Basemap | OpenStreetMap via CARTO | ODbL |
| Population | WorldPop / GHSL | CC BY |
| Exposure geography | OpenStreetMap | ODbL |

## Licence

MIT. Built for NOVA 2026.
