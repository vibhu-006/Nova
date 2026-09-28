"""Budget-constrained selection of cooling interventions.

This is the part that makes UMBRA a planning tool rather than another heat
map. Given a budget, it answers: which cells, which treatment, what does it
cost, and how many degrees of relief does it buy for how many people.

Benefit is measured in **person-degrees of WBGT relief** -- degrees of heat
stress removed, multiplied by the exposure-weighted population standing in
it, counted only where stress exceeds the occupational caution threshold.
Cooling a cell that was already safe scores zero.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import (
    INTERVENTIONS,
    LST_TO_AIR_SLOPE,
    REFERENCE_RH_PCT,
    WBGT_THRESHOLDS,
    City,
    Intervention,
)
from .model import LSTSurrogate
from .risk import wbgt


@dataclass
class PlanItem:
    hex_id: str
    lat: float
    lon: float
    intervention: str
    intervention_label: str
    coverage: float
    cost_usd: float
    cost_local: float
    delta_lst_c: float
    delta_wbgt_c: float
    exposed_pop: float
    person_degrees: float
    wbgt_before_c: float
    wbgt_after_c: float
    stress_band_before: str


@dataclass
class Plan:
    city: str
    currency: str
    budget_usd: float
    budget_local: float
    spent_usd: float
    spent_local: float
    items: list[PlanItem]
    total_person_degrees: float
    people_reached: float
    people_moved_below_high: float
    people_moved_below_extreme: float
    people_with_meaningful_relief: float
    mean_delta_wbgt_c: float
    max_delta_wbgt_c: float
    cells_treated: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["items"] = [asdict(i) if not isinstance(i, dict) else i for i in self.items]
        return d


def evaluate_candidates(
    hexes: pd.DataFrame,
    surrogate: LSTSurrogate,
    city: City,
    rh_pct: float = REFERENCE_RH_PCT,
    interventions: tuple[Intervention, ...] = INTERVENTIONS,
) -> pd.DataFrame:
    """Score every (cell, intervention) pair.

    Returns one row per candidate with cost, predicted cooling and benefit.
    This table is computed once and reused for every budget the user drags
    the slider to, which is what makes the UI feel instant.
    """
    from .risk import lst_to_air_temp

    rows: list[pd.DataFrame] = []
    lst_before = hexes["lst_c"].to_numpy(dtype=float)
    air_before = lst_to_air_temp(lst_before)
    wbgt_before = wbgt(air_before, rh_pct)
    excess_before = np.clip(wbgt_before - WBGT_THRESHOLDS["caution"], 0.0, None)
    exposed = hexes["exposed_pop"].to_numpy(dtype=float)

    for iv in interventions:
        coverage = surrogate.applicability(hexes, iv)
        # Below the minimum deployable share this is not a project, it is a
        # rounding error with a benefit-to-cost ratio.
        viable = coverage >= iv.min_coverage
        delta_lst = surrogate.counterfactual(hexes, iv, coverage=coverage)

        air_after = air_before + LST_TO_AIR_SLOPE * delta_lst
        wbgt_after = wbgt(air_after, rh_pct)
        excess_after = np.clip(wbgt_after - WBGT_THRESHOLDS["caution"], 0.0, None)

        # Only relief above the caution threshold counts as benefit.
        relief = excess_before - excess_after
        person_degrees = relief * exposed

        cost_usd = iv.fixed_cost_usd + iv.cost_per_cell_usd * coverage
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(cost_usd > 1.0, person_degrees / np.maximum(cost_usd, 1.0), 0.0)

        rows.append(
            pd.DataFrame(
                {
                    "hex_id": hexes["hex_id"].to_numpy(),
                    "lat": hexes["lat"].to_numpy(),
                    "lon": hexes["lon"].to_numpy(),
                    "intervention": iv.key,
                    "intervention_label": iv.label,
                    "coverage": coverage,
                    "cost_usd": cost_usd,
                    "delta_lst_c": delta_lst,
                    "delta_wbgt_c": wbgt_after - wbgt_before,
                    "wbgt_before_c": wbgt_before,
                    "wbgt_after_c": wbgt_after,
                    "exposed_pop": exposed,
                    "person_degrees": person_degrees,
                    "benefit_per_usd": ratio,
                    "stress_band_before": hexes["stress_band"].to_numpy(),
                    "viable": viable,
                }
            )
        )

    cands = pd.concat(rows, ignore_index=True)
    # Anything that costs real money and buys no measurable relief is noise.
    keep = cands["viable"] & (cands["cost_usd"] > 1.0) & (cands["person_degrees"] > 1e-6)
    return cands[keep].drop(columns=["viable"]).reset_index(drop=True)


def build_plan(
    candidates: pd.DataFrame,
    hexes: pd.DataFrame,
    city: City,
    budget_local: float,
    max_per_cell: int = 1,
) -> Plan:
    """Greedy knapsack over candidates, ranked by benefit per unit cost.

    A cell may receive at most `max_per_cell` treatments, because stacking
    interventions in one place has strongly diminishing returns that the
    surrogate is not trained to represent. This is a deliberate conservatism:
    the plan under-claims rather than over-claims.

    Greedy is within (1 - 1/e) of optimal for this submodular-ish objective
    and runs in milliseconds, which matters when the budget slider is live.
    An exact ILP is available in `notes/` for the final written report.
    """
    budget_usd = budget_local / city.fx_per_usd
    ranked = candidates.sort_values("benefit_per_usd", ascending=False)

    taken: dict[str, int] = {}
    items: list[PlanItem] = []
    spent = 0.0

    for row in ranked.itertuples(index=False):
        if spent + row.cost_usd > budget_usd:
            continue
        if taken.get(row.hex_id, 0) >= max_per_cell:
            continue
        taken[row.hex_id] = taken.get(row.hex_id, 0) + 1
        spent += float(row.cost_usd)
        items.append(
            PlanItem(
                hex_id=row.hex_id,
                lat=float(row.lat),
                lon=float(row.lon),
                intervention=row.intervention,
                intervention_label=row.intervention_label,
                coverage=round(float(row.coverage), 3),
                cost_usd=round(float(row.cost_usd), 2),
                cost_local=round(float(row.cost_usd) * city.fx_per_usd, 2),
                delta_lst_c=round(float(row.delta_lst_c), 3),
                delta_wbgt_c=round(float(row.delta_wbgt_c), 3),
                exposed_pop=round(float(row.exposed_pop), 1),
                person_degrees=round(float(row.person_degrees), 1),
                wbgt_before_c=round(float(row.wbgt_before_c), 2),
                wbgt_after_c=round(float(row.wbgt_after_c), 2),
                stress_band_before=str(row.stress_band_before),
            )
        )
        if spent >= budget_usd:
            break

    deltas = np.array([i.delta_wbgt_c for i in items]) if items else np.array([0.0])
    pop_moved = sum(
        i.exposed_pop
        for i in items
        if i.wbgt_before_c >= WBGT_THRESHOLDS["high"] > i.wbgt_after_c
    )
    pop_moved_extreme = sum(
        i.exposed_pop
        for i in items
        if i.wbgt_before_c >= WBGT_THRESHOLDS["extreme"] > i.wbgt_after_c
    )
    # Crossing a threshold is a blunt measure -- a cell at 31.9 C that cools
    # to 30.1 C has gained real protection and crossed nothing. Half a degree
    # of WBGT is roughly one work-rest cycle per hour under ISO 7243 heavy
    # work, so it is a defensible floor for "this mattered".
    pop_relief = sum(i.exposed_pop for i in items if i.delta_wbgt_c <= -0.5)

    return Plan(
        city=city.name,
        currency=city.currency,
        budget_usd=round(budget_usd, 2),
        budget_local=round(budget_local, 2),
        spent_usd=round(spent, 2),
        spent_local=round(spent * city.fx_per_usd, 2),
        items=items,
        total_person_degrees=round(sum(i.person_degrees for i in items), 1),
        people_reached=round(sum(i.exposed_pop for i in items), 1),
        people_moved_below_high=round(pop_moved, 1),
        people_moved_below_extreme=round(pop_moved_extreme, 1),
        people_with_meaningful_relief=round(pop_relief, 1),
        mean_delta_wbgt_c=round(float(deltas.mean()), 3),
        max_delta_wbgt_c=round(float(deltas.min()), 3),
        cells_treated=len(items),
    )


def marginal_curve(
    candidates: pd.DataFrame,
    hexes: pd.DataFrame,
    city: City,
    budgets_local: list[float],
) -> list[dict]:
    """Benefit as a function of budget -- the diminishing-returns curve.

    Municipalities do not ask "what does one crore buy"; they ask "where does
    the next crore stop being worth it". This answers that.
    """
    out = []
    for b in budgets_local:
        plan = build_plan(candidates, hexes, city, b)
        out.append(
            {
                "budget_local": b,
                "spent_local": plan.spent_local,
                "cells": plan.cells_treated,
                "person_degrees": plan.total_person_degrees,
                "people_reached": plan.people_reached,
            }
        )
    return out
