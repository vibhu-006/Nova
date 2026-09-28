"""Tests for the parts that would embarrass us if they were wrong.

These are not coverage theatre. Each one guards a claim the pitch makes:
that cooling never predicts warming, that the plan respects its budget, that
benefit is exposure-weighted rather than temperature-only, and that the
validation split is spatial rather than random.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from umbra import features, optimize, risk, synth
from umbra.config import INTERVENTIONS_BY_KEY, WBGT_THRESHOLDS, get_city
from umbra.model import LSTSurrogate, spatial_blocks


@pytest.fixture(scope="module")
def city():
    return get_city("mysuru")


@pytest.fixture(scope="module")
def hexes(city):
    points = synth.generate_city(city, grid=120, seed=1)
    h = features.to_hexes(points)
    return risk.compute_risk(h)


@pytest.fixture(scope="module")
def fitted(hexes):
    m = LSTSurrogate()
    m.fit(hexes)
    return m


# --------------------------------------------------------------- pipeline --


def test_hex_aggregation_preserves_extent(city):
    points = synth.generate_city(city, grid=100, seed=2)
    h = features.to_hexes(points)
    assert len(h) > 50
    west, south, east, north = city.bbox
    assert h["lat"].between(south - 0.01, north + 0.01).all()
    assert h["lon"].between(west - 0.01, east + 0.01).all()


def test_sparse_cells_are_dropped(city):
    points = synth.generate_city(city, grid=100, seed=3)
    h = features.to_hexes(points)
    assert (h["n_obs"] >= 4).all()


def test_geojson_rings_are_closed(hexes):
    geo = features.to_geojson(hexes.head(25))
    for f in geo["features"]:
        ring = f["geometry"]["coordinates"][0]
        assert ring[0] == ring[-1], "polygon ring must close"
        assert len(ring) == 7, "an H3 cell has six corners"


# ------------------------------------------------------------------ model --


def test_validation_split_is_spatial_not_random(hexes):
    blocks = spatial_blocks(hexes, n_side=6)
    assert len(np.unique(blocks)) > 1
    # Cells in one block must be geographically contiguous, so the spread of
    # coordinates inside a block is far smaller than across the whole city.
    for b in np.unique(blocks)[:5]:
        sel = hexes[blocks == b]
        if len(sel) < 5:
            continue
        assert np.ptp(sel["lat"]) < np.ptp(hexes["lat"])
        assert np.ptp(sel["lon"]) < np.ptp(hexes["lon"])


def test_model_beats_the_mean_predictor(fitted):
    r = fitted.report
    assert r.mae_c < r.baseline_mae_c * 0.7, "surrogate must beat predicting the mean"
    assert 0.0 < r.mae_c < 3.0, "implausible error magnitude"
    assert r.n_test > 0 and r.n_train > r.n_test


def test_counterfactual_never_predicts_warming(fitted, hexes):
    """The optimiser would happily propose trees to heat a block if it could."""
    for iv in INTERVENTIONS_BY_KEY.values():
        cov = fitted.applicability(hexes, iv)
        delta = fitted.counterfactual(hexes, iv, coverage=cov)
        assert (delta <= 1e-9).all(), f"{iv.key} predicted warming"


def test_more_canopy_cools_at_least_as_much(fitted, hexes):
    canopy = INTERVENTIONS_BY_KEY["canopy"]
    small = fitted.counterfactual(hexes, canopy, coverage=0.2)
    large = fitted.counterfactual(hexes, canopy, coverage=0.8)
    assert (large <= small + 1e-9).all(), "monotonicity in coverage violated"


def test_cool_roofs_are_not_proposed_where_there_are_no_roofs(fitted, hexes):
    roof = INTERVENTIONS_BY_KEY["cool_roof"]
    cov = fitted.applicability(hexes, roof)
    unbuilt = hexes["built_frac"].to_numpy() < 0.05
    if unbuilt.any():
        assert (cov[unbuilt] < roof.min_coverage).all()


# ------------------------------------------------------------------- risk --


def test_wbgt_rises_with_temperature_and_humidity():
    assert risk.wbgt(np.array([40.0])) > risk.wbgt(np.array([30.0]))
    assert risk.wbgt(np.array([35.0]), 80) > risk.wbgt(np.array([35.0]), 30)


def test_risk_is_zero_below_the_caution_threshold(hexes):
    cool = hexes["wbgt_c"] < WBGT_THRESHOLDS["caution"]
    if cool.any():
        assert (hexes.loc[cool, "risk_score"] == 0).all()


def test_outdoor_workers_are_weighted_above_residents():
    df = pd.DataFrame(
        {"population": [1000.0, 1000.0], "outdoor_workers": [0.0, 1000.0]}
    )
    w = risk.exposure_weight(df)
    assert w[1] > w[0], "an outdoor workforce must raise exposure weight"


def test_hot_and_empty_scores_below_warm_and_crowded(hexes):
    """The central claim of the risk layer, stated as a test."""
    hot_empty = hexes[(hexes["wbgt_c"] > hexes["wbgt_c"].quantile(0.9))
                      & (hexes["exposed_pop"] < hexes["exposed_pop"].quantile(0.1))]
    warm_full = hexes[(hexes["wbgt_c"] > hexes["wbgt_c"].quantile(0.6))
                      & (hexes["exposed_pop"] > hexes["exposed_pop"].quantile(0.9))]
    if len(hot_empty) and len(warm_full):
        assert warm_full["risk_score"].median() > hot_empty["risk_score"].median()


# -------------------------------------------------------------- optimiser --


@pytest.fixture(scope="module")
def candidates(hexes, fitted, city):
    return optimize.evaluate_candidates(hexes, fitted, city)


def test_candidates_respect_minimum_project_size(candidates):
    for key, iv in INTERVENTIONS_BY_KEY.items():
        sel = candidates[candidates["intervention"] == key]
        if len(sel):
            assert (sel["coverage"] >= iv.min_coverage - 1e-9).all()


def test_plan_never_exceeds_budget(candidates, hexes, city):
    for budget in (5e6, 4e7, 2e8):
        plan = optimize.build_plan(candidates, hexes, city, budget)
        assert plan.spent_local <= budget + 1.0, "budget overrun"


def test_plan_treats_each_cell_once(candidates, hexes, city):
    plan = optimize.build_plan(candidates, hexes, city, 2e8)
    ids = [i.hex_id for i in plan.items]
    assert len(ids) == len(set(ids))


def test_more_budget_never_buys_less_relief(candidates, hexes, city):
    curve = optimize.marginal_curve(
        candidates, hexes, city, [1e7, 2e7, 4e7, 8e7, 1.6e8]
    )
    vals = [c["person_degrees"] for c in curve]
    assert vals == sorted(vals), "relief must be non-decreasing in budget"


def test_plan_prefers_populated_cells_over_merely_hot_ones(candidates, hexes, city):
    """A temperature-only ranking would invert this."""
    plan = optimize.build_plan(candidates, hexes, city, 4e7)
    assert plan.items, "expected a non-empty plan"
    chosen = np.mean([i.exposed_pop for i in plan.items])
    citywide = hexes["exposed_pop"].mean()
    assert chosen > citywide, "selected cells should be busier than average"


def test_empty_budget_yields_empty_plan(candidates, hexes, city):
    plan = optimize.build_plan(candidates, hexes, city, 1.0)
    assert plan.cells_treated == 0
    assert plan.total_person_degrees == 0
