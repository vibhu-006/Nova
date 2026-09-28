"""HTTP API and static host for the UMBRA web client.

The expensive work -- imagery, feature engineering, model fitting, scoring
every (cell, intervention) pair -- happens once per city at startup and is
cached in memory. Dragging the budget slider then only re-runs the greedy
knapsack over a precomputed candidate table, which is a few milliseconds.
That is deliberate: a planning tool people argue over in a meeting has to
respond at the speed of the argument.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import features, optimize, pipeline
from .config import CITIES, DEFAULT_CITY, INTERVENTIONS, WBGT_THRESHOLDS, get_city

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parents[2] / "web"

app = FastAPI(
    title="UMBRA",
    description="Urban Microclimate Budgeting & Risk Atlas",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=8)
def artifacts(city_key: str) -> pipeline.Artifacts:
    """Build (or return cached) pipeline output for a city."""
    log.info("building artifacts for %s", city_key)
    return pipeline.run(city_key, save=False)


class PlanRequest(BaseModel):
    city: str = Field(default=DEFAULT_CITY)
    budget: float = Field(default=40_000_000, gt=0, description="budget in local currency")
    interventions: list[str] | None = Field(
        default=None, description="restrict the portfolio to these intervention keys"
    )


@app.get("/api/cities")
def list_cities() -> dict:
    return {
        "default": DEFAULT_CITY,
        "cities": [
            {
                "key": k,
                "name": c.name,
                "country": c.country,
                "currency": c.currency,
                "centroid": c.centroid,
                "bbox": c.bbox,
            }
            for k, c in sorted(CITIES.items())
        ],
    }


@app.get("/api/interventions")
def list_interventions() -> dict:
    return {
        "thresholds": WBGT_THRESHOLDS,
        "interventions": [
            {
                "key": iv.key,
                "label": iv.label,
                "description": iv.description,
                "deltas": iv.deltas,
                "cost_per_cell_usd": iv.cost_per_cell_usd,
                "fixed_cost_usd": iv.fixed_cost_usd,
                "min_coverage": iv.min_coverage,
                "max_coverage": iv.max_coverage,
                "source": iv.source,
            }
            for iv in INTERVENTIONS
        ],
    }


@app.get("/api/city/{city_key}")
def city_detail(city_key: str) -> JSONResponse:
    try:
        art = artifacts(city_key)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    geo = features.to_geojson(
        art.hexes,
        properties=[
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
        ],
    )
    return JSONResponse({"summary": art.summary, "hexes": geo})


@app.post("/api/plan")
def build_plan(req: PlanRequest) -> JSONResponse:
    try:
        art = artifacts(req.city)
        city = get_city(req.city)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    cands = art.candidates
    if req.interventions:
        cands = cands[cands["intervention"].isin(req.interventions)]
        if cands.empty:
            raise HTTPException(
                status_code=400, detail="no candidates for the selected interventions"
            )

    plan = optimize.build_plan(cands, art.hexes, city, req.budget)

    # Geometry for the treated cells, so the client can draw the plan without
    # a second round trip or a client-side H3 dependency.
    plan_features = []
    for rank, item in enumerate(plan.items, start=1):
        plan_features.append(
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
        )

    plan_geo = {"type": "FeatureCollection", "features": plan_features}
    return JSONResponse({"plan": plan.to_dict(), "geojson": plan_geo})


@app.post("/api/curve")
def budget_curve(req: PlanRequest) -> JSONResponse:
    art = artifacts(req.city)
    city = get_city(req.city)
    steps = [req.budget * f for f in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)]
    return JSONResponse(
        {"curve": optimize.marginal_curve(art.candidates, art.hexes, city, steps)}
    )


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "cities": sorted(CITIES)}


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")
