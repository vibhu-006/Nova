"""Export a standalone, API-free build of the web client.

Produces ``dist/index.html`` with the city atlas, a precomputed plan at every
slider position and the budget curve inlined as ``window.UMBRA_STATIC``. The
result is one file that can be opened from disk, attached to a submission, or
hosted anywhere static -- no Python, no server, no network beyond the basemap
tiles.

    python scripts/export_static.py --city mysuru --out dist/index.html
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from umbra import features, optimize, pipeline  # noqa: E402
from umbra.config import CITIES, DEFAULT_CITY, get_city  # noqa: E402

# Slider positions in the client: value 5..400 step 5, budget = value * 1e6.
SLIDER_MIN, SLIDER_MAX, SLIDER_STEP = 5, 400, 5
# Precomputing all 80 positions bloats the bundle; 20 well-spread steps are
# visually indistinguishable while dragging and keep the file small.
EXPORT_STEPS = 20

GEO_PROPERTIES = [
    "lst_c",
    "wbgt_c",
    "stress_band",
    "risk_score",
    "risk_share",
    "population",
    "outdoor_workers",
    "exposed_pop",
    "ndvi",
    "albedo",
    "built_frac",
]


# Must mirror BUDGET_UNIT in web/index.html: the client maps slider position
# to a budget with these, and the static bundle has to precompute the same
# values or the snap-to-nearest lookup drifts.
BUDGET_UNIT = {"INR": 1e7, "AED": 1e6, "USD": 1e6}


def budget_steps(currency: str) -> list[float]:
    unit = BUDGET_UNIT.get(currency, 1e6) / 10
    lo, hi = SLIDER_MIN * unit, SLIDER_MAX * unit
    return [round(lo + (hi - lo) * i / (EXPORT_STEPS - 1), 2) for i in range(EXPORT_STEPS)]


def plan_payload(art, city, budget: float) -> dict:
    plan = optimize.build_plan(art.candidates, art.hexes, city, budget)
    feats = [
        {
            "type": "Feature",
            "id": rank,
            "geometry": {
                "type": "Polygon",
                "coordinates": [features.hex_boundary(item.hex_id)],
            },
            "properties": {
                "hex_id": item.hex_id,
                "rank": rank,
                "intervention": item.intervention,
                "intervention_label": item.intervention_label,
                "delta_wbgt_c": item.delta_wbgt_c,
                "delta_lst_c": item.delta_lst_c,
                "wbgt_before_c": item.wbgt_before_c,
                "wbgt_after_c": item.wbgt_after_c,
                "cost_local": item.cost_local,
                "exposed_pop": item.exposed_pop,
            },
        }
        for rank, item in enumerate(plan.items, start=1)
    ]
    return {"plan": plan.to_dict(), "geojson": {"type": "FeatureCollection", "features": feats}}


def build(city_keys: list[str]) -> dict:
    detail: dict[str, dict] = {}
    budgets: dict[str, list[float]] = {}

    for key in city_keys:
        print(f"  building {key} …", flush=True)
        art = pipeline.run(key, save=False)
        city = get_city(key)
        steps = budget_steps(city.currency)
        budgets[key] = steps
        detail[key] = {
            "summary": art.summary,
            "hexes": features.to_geojson(art.hexes, properties=GEO_PROPERTIES),
            "budgets": steps,
            "plans": {str(b): plan_payload(art, city, b) for b in steps},
            "curve": optimize.marginal_curve(
                art.candidates, art.hexes, city, [steps[0] * (2**i) for i in range(7)]
            ),
        }

    return {
        "default": city_keys[0],
        "budgets": budgets,
        "cities": [
            {
                "key": k,
                "name": CITIES[k].name,
                "country": CITIES[k].country,
                "currency": CITIES[k].currency,
                "centroid": CITIES[k].centroid,
                "bbox": CITIES[k].bbox,
            }
            for k in city_keys
        ],
        "detail": detail,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city", action="append", default=None, help="repeatable")
    ap.add_argument("--out", default="dist/index.html")
    args = ap.parse_args()

    keys = args.city or [DEFAULT_CITY]
    for k in keys:
        get_city(k)  # fail fast on a bad key

    bundle = build(keys)
    payload = json.dumps(bundle, separators=(",", ":"), default=str)

    html = (REPO / "web" / "index.html").read_text()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    inject = f"<script>window.UMBRA_STATIC={payload};</script>"

    # The static payload must be defined before the client script runs.
    marker = '<script src="https://cdn.jsdelivr.net/npm/maplibre-gl'
    if marker not in html:
        raise SystemExit("could not find the maplibre script tag to anchor the injection")
    html = html.replace(marker, inject + "\n" + marker, 1)

    out.write_text(html)
    mb = out.stat().st_size / 1e6
    print(
        f"\n  wrote {out}  ({mb:.2f} MB, {len(keys)} city/cities, "
        f"{EXPORT_STEPS} budget steps)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
