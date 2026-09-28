"""Heat stress and human exposure.

Temperature is not risk. A 48 °C rooftop above an empty godown and a 42 °C
bus interchange at shift change are not the same problem, and a planning
tool that ranks them by temperature alone will send the money to the wrong
place.

This module converts surface temperature into an occupational heat-stress
index and weights it by who is actually standing in it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    LST_TO_AIR_INTERCEPT,
    LST_TO_AIR_SLOPE,
    OUTDOOR_WORKER_WEIGHT,
    REFERENCE_RH_PCT,
    WBGT_THRESHOLDS,
)


def lst_to_air_temp(lst_c: np.ndarray) -> np.ndarray:
    """Surface temperature to 2 m air temperature.

    A linear transfer, which is a real simplification: the true relationship
    depends on wind, surface roughness and time since solar noon. Calibrate
    ``LST_TO_AIR_*`` against local weather stations before operational use.
    """
    return LST_TO_AIR_INTERCEPT + LST_TO_AIR_SLOPE * np.asarray(lst_c, dtype=float)


def vapour_pressure_hpa(air_temp_c: np.ndarray, rh_pct: float) -> np.ndarray:
    """Ambient water vapour pressure via the Magnus-Tetens saturation curve."""
    t = np.asarray(air_temp_c, dtype=float)
    sat = 6.105 * np.exp(17.27 * t / (237.7 + t))
    return (rh_pct / 100.0) * sat


def wbgt(air_temp_c: np.ndarray, rh_pct: float = REFERENCE_RH_PCT) -> np.ndarray:
    """Simplified outdoor wet-bulb globe temperature (°C).

    Australian Bureau of Meteorology approximation, valid for moderate wind
    and full sun. It ignores radiant load from surrounding surfaces, so it is
    conservative in dense urban canyons.
    """
    t = np.asarray(air_temp_c, dtype=float)
    e = vapour_pressure_hpa(t, rh_pct)
    return 0.567 * t + 0.393 * e + 3.94


def stress_band(wbgt_c: np.ndarray) -> np.ndarray:
    """Label each cell against occupational thresholds for heavy work."""
    w = np.asarray(wbgt_c, dtype=float)
    out = np.full(w.shape, "safe", dtype=object)
    out[w >= WBGT_THRESHOLDS["caution"]] = "caution"
    out[w >= WBGT_THRESHOLDS["high"]] = "high"
    out[w >= WBGT_THRESHOLDS["extreme"]] = "extreme"
    return out


def exposure_weight(hexes: pd.DataFrame) -> np.ndarray:
    """Effective exposed population per cell.

    Outdoor workers accumulate many more exposure-hours in peak heat than the
    general population, so they are weighted up rather than counted once.
    """
    pop = hexes["population"].to_numpy(dtype=float)
    outdoor = hexes["outdoor_workers"].to_numpy(dtype=float)
    return (pop - outdoor) + OUTDOOR_WORKER_WEIGHT * outdoor


def compute_risk(hexes: pd.DataFrame, rh_pct: float = REFERENCE_RH_PCT) -> pd.DataFrame:
    """Attach air temperature, WBGT, stress band, exposure and a risk score.

    ``risk_score`` is exposure-weighted heat stress *above the caution
    threshold*. Cells below the threshold score zero: they are not a heat
    problem and should not compete for a cooling budget.
    """
    out = hexes.copy()
    out["air_temp_c"] = lst_to_air_temp(out["lst_c"].to_numpy())
    out["wbgt_c"] = wbgt(out["air_temp_c"].to_numpy(), rh_pct)
    out["stress_band"] = stress_band(out["wbgt_c"].to_numpy())
    out["exposed_pop"] = exposure_weight(out)

    excess = np.clip(out["wbgt_c"].to_numpy() - WBGT_THRESHOLDS["caution"], 0.0, None)
    out["wbgt_excess_c"] = excess
    out["risk_score"] = excess * out["exposed_pop"].to_numpy()

    total = out["risk_score"].sum()
    out["risk_share"] = out["risk_score"] / total if total > 0 else 0.0
    return out


def city_summary(hexes: pd.DataFrame) -> dict:
    """Headline figures for the deck and the API."""
    exposed = hexes["exposed_pop"].to_numpy()
    above = hexes["wbgt_c"].to_numpy() >= WBGT_THRESHOLDS["high"]
    return {
        "cells": int(len(hexes)),
        "population": float(hexes["population"].sum()),
        "outdoor_workers": float(hexes["outdoor_workers"].sum()),
        "mean_lst_c": float(hexes["lst_c"].mean()),
        "max_lst_c": float(hexes["lst_c"].max()),
        "lst_range_c": float(hexes["lst_c"].max() - hexes["lst_c"].min()),
        "mean_wbgt_c": float(hexes["wbgt_c"].mean()),
        "pop_above_high_threshold": float(hexes.loc[above, "population"].sum()),
        "share_above_high_threshold": float(
            exposed[above].sum() / exposed.sum() if exposed.sum() else 0.0
        ),
        "band_counts": hexes["stress_band"].value_counts().to_dict(),
    }
