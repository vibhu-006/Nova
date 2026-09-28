"""End-to-end pipeline orchestration.

One entry point, ``run``, that goes from a city key to a fitted model, a
risk-scored hex table, a scored candidate set and a saved artifact bundle.
The API and the CLI both call it; nothing else should need to know the order
of the stages.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import features, optimize, risk, synth
from .config import DATA_DIR, City, get_city
from .model import LSTSurrogate, ModelReport

log = logging.getLogger(__name__)


@dataclass
class Artifacts:
    city: City
    hexes: pd.DataFrame
    candidates: pd.DataFrame
    surrogate: LSTSurrogate
    report: ModelReport
    summary: dict
    elapsed_s: float

    @property
    def source(self) -> str:
        return str(self.hexes.get("source", pd.Series(["unknown"])).iloc[0])


def run(
    city_key: str | None = None,
    use_satellite: bool = False,
    grid: int = 220,
    seed: int = 20261114,
    save: bool = True,
) -> Artifacts:
    """Run the whole pipeline and return everything downstream needs."""
    t0 = time.perf_counter()
    city = get_city(city_key)

    if use_satellite:
        from . import fetch

        log.info("acquiring imagery for %s from STAC", city.name)
        points = fetch.build_points(city)
    else:
        log.info("generating synthetic surface for %s", city.name)
        points = synth.generate_city(city, grid=grid, seed=seed)

    log.info("aggregating %d observations to H3 cells", len(points))
    hexes = features.to_hexes(points)

    log.info("scoring heat stress and exposure")
    hexes = risk.compute_risk(hexes)

    log.info("fitting LST surrogate on %d cells", len(hexes))
    surrogate = LSTSurrogate()
    report = surrogate.fit(hexes)
    log.info("model: %s", report.summary())

    log.info("evaluating intervention candidates")
    candidates = optimize.evaluate_candidates(hexes, surrogate, city)
    log.info("%d viable (cell, intervention) candidates", len(candidates))

    summary = risk.city_summary(hexes)
    summary["model"] = {
        "mae_c": round(report.mae_c, 3),
        "rmse_c": round(report.rmse_c, 3),
        "r2": round(report.r2, 4),
        "baseline_mae_c": round(report.baseline_mae_c, 3),
        "n_train": report.n_train,
        "n_test": report.n_test,
        "feature_importance": report.feature_importance,
    }
    summary["data_source"] = str(points["source"].iloc[0])
    summary["city"] = {
        "key": city.key,
        "name": city.name,
        "country": city.country,
        "currency": city.currency,
        "centroid": city.centroid,
        "bbox": city.bbox,
    }

    art = Artifacts(
        city=city,
        hexes=hexes,
        candidates=candidates,
        surrogate=surrogate,
        report=report,
        summary=summary,
        elapsed_s=time.perf_counter() - t0,
    )

    if save:
        save_artifacts(art)
    return art


def save_artifacts(art: Artifacts, data_dir: Path | None = None) -> Path:
    """Persist hexes, candidates and summary for the API to serve."""
    out = Path(data_dir or DATA_DIR) / art.city.key
    out.mkdir(parents=True, exist_ok=True)

    art.hexes.to_parquet(out / "hexes.parquet", index=False)
    art.candidates.to_parquet(out / "candidates.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(art.summary, indent=2, default=str))

    geo = features.to_geojson(
        art.hexes,
        properties=[
            "lst_c",
            "wbgt_c",
            "stress_band",
            "risk_score",
            "population",
            "outdoor_workers",
            "exposed_pop",
            "ndvi",
            "albedo",
            "built_frac",
        ],
    )
    (out / "hexes.geojson").write_text(json.dumps(geo))
    log.info("wrote artifacts to %s", out)
    return out
