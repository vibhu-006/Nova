"""The LST surrogate.

A gradient-boosted regressor that predicts land surface temperature from
urban surface morphology. Its value is not the prediction -- we already
observe LST from the satellite -- but the *counterfactual*: change the
vegetation or albedo of a cell and ask the model what the temperature
becomes.

Two things keep this honest:

1. **Spatial block validation.** Neighbouring hexagons are strongly
   correlated, so a random train/test split leaks and flatters the score by
   a wide margin. Cells are assigned to a coarse spatial grid and whole
   blocks are held out.

2. **Monotone constraints.** More vegetation, higher albedo and more water
   must never *raise* predicted temperature. Boosted trees will happily fit
   such an inversion in a sparse corner of feature space, and the optimiser
   would then propose planting trees to make a block hotter. The constraints
   make that unrepresentable rather than merely unlikely.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import FEATURE_BOUNDS, MODEL_FEATURES, Intervention

# -1 forces a non-increasing response, +1 non-decreasing, 0 unconstrained.
_MONOTONE = {
    "ndvi": -1,
    "albedo": -1,
    "water_frac": -1,
    "built_frac": 1,
    "ndbi": 1,
    "water_dist_km": 1,
    "elevation_m": 0,
    "sky_view_factor": 0,
}


@dataclass
class ModelReport:
    """Validation summary, quoted verbatim on the pitch deck."""

    mae_c: float
    rmse_c: float
    r2: float
    n_train: int
    n_test: int
    n_blocks: int
    baseline_mae_c: float
    feature_importance: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"MAE {self.mae_c:.2f} °C | RMSE {self.rmse_c:.2f} °C | "
            f"R² {self.r2:.3f} | spatial-block holdout "
            f"({self.n_train} train / {self.n_test} test cells across "
            f"{self.n_blocks} blocks) | mean-predictor baseline MAE "
            f"{self.baseline_mae_c:.2f} °C"
        )


def spatial_blocks(hexes: pd.DataFrame, n_side: int = 6) -> np.ndarray:
    """Assign each cell to one of `n_side` x `n_side` contiguous blocks."""
    lat, lon = hexes["lat"].to_numpy(), hexes["lon"].to_numpy()
    yi = np.clip(
        ((lat - lat.min()) / (np.ptp(lat) + 1e-12) * n_side).astype(int), 0, n_side - 1
    )
    xi = np.clip(
        ((lon - lon.min()) / (np.ptp(lon) + 1e-12) * n_side).astype(int), 0, n_side - 1
    )
    return yi * n_side + xi


class LSTSurrogate:
    """Learned mapping from urban surface morphology to land surface temperature."""

    def __init__(self, features: tuple[str, ...] = MODEL_FEATURES, seed: int = 7):
        self.features = tuple(f for f in features)
        self.seed = seed
        self.booster: lgb.LGBMRegressor | None = None
        self.report: ModelReport | None = None

    # -- training ----------------------------------------------------------

    def _make_model(self) -> lgb.LGBMRegressor:
        # Huber rather than plain L2: thermal composites carry occasional
        # outliers (cloud shadow edges, water specular returns) and we do not
        # want a handful of them steering the whole surface. LightGBM refuses
        # monotone constraints under an L1 objective, and the constraints
        # matter more than the last fraction of robustness.
        return lgb.LGBMRegressor(
            objective="huber",
            alpha=2.0,
            n_estimators=600,
            learning_rate=0.045,
            num_leaves=31,
            min_child_samples=18,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            monotone_constraints=[_MONOTONE.get(f, 0) for f in self.features],
            importance_type="gain",
            random_state=self.seed,
            verbose=-1,
        )

    def fit(self, hexes: pd.DataFrame, holdout_blocks: int = 9) -> ModelReport:
        missing = [f for f in self.features if f not in hexes.columns]
        if missing:
            raise KeyError(f"missing model features: {missing}")

        blocks = spatial_blocks(hexes)
        rng = np.random.default_rng(self.seed)
        unique = np.unique(blocks)
        held = rng.choice(unique, size=min(holdout_blocks, len(unique) - 1), replace=False)
        test_mask = np.isin(blocks, held)

        X = hexes[list(self.features)]
        y = hexes["lst_c"].to_numpy()

        model = self._make_model()
        model.fit(X[~test_mask], y[~test_mask])

        pred = model.predict(X[test_mask])
        truth = y[test_mask]
        err = pred - truth
        ss_res = float(np.sum(err**2))
        ss_tot = float(np.sum((truth - truth.mean()) ** 2))

        # Refit on everything for deployment, after scoring honestly.
        final = self._make_model()
        final.fit(X, y)
        self.booster = final

        raw = final.feature_importances_
        shares = (raw / max(1, raw.sum())).tolist()
        importance = dict(zip(self.features, shares, strict=True))
        self.report = ModelReport(
            mae_c=float(np.mean(np.abs(err))),
            rmse_c=float(np.sqrt(np.mean(err**2))),
            r2=1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            n_train=int((~test_mask).sum()),
            n_test=int(test_mask.sum()),
            n_blocks=int(len(unique)),
            baseline_mae_c=float(np.mean(np.abs(truth - y[~test_mask].mean()))),
            feature_importance={k: round(v, 4) for k, v in importance.items()},
        )
        return self.report

    # -- inference ---------------------------------------------------------

    def predict(self, hexes: pd.DataFrame) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("model not fitted")
        return self.booster.predict(hexes[list(self.features)])

    def counterfactual(
        self,
        hexes: pd.DataFrame,
        intervention: Intervention,
        coverage: float | np.ndarray | None = None,
    ) -> np.ndarray:
        """Predicted temperature change (°C, negative = cooler) per cell.

        The intervention's feature deltas are applied, scaled by the share of
        the cell that can actually be treated, then clipped to each feature's
        physical range. The difference of two model predictions -- rather than
        the difference between prediction and observation -- keeps model bias
        from leaking into the estimated effect.
        """
        if self.booster is None:
            raise RuntimeError("model not fitted")

        cov = intervention.max_coverage if coverage is None else coverage
        cov = np.asarray(cov, dtype=float)

        before = hexes[list(self.features)].copy()
        after = before.copy()
        for feat, delta in intervention.deltas.items():
            if feat not in after.columns:
                continue
            lo, hi = FEATURE_BOUNDS.get(feat, (-np.inf, np.inf))
            after[feat] = np.clip(after[feat].to_numpy() + delta * cov, lo, hi)

        delta_t = self.booster.predict(after) - self.booster.predict(before)
        # Monotone constraints guarantee the sign, but clip anyway so a future
        # change to the constraint set cannot silently produce warming.
        return np.minimum(delta_t, 0.0)

    def applicability(self, hexes: pd.DataFrame, intervention: Intervention) -> np.ndarray:
        """Fraction of each cell the intervention can realistically treat.

        You cannot put a cool roof on a cell with no roofs, or plant a canopy
        on open water. Ignoring this is the fastest way to produce a plan that
        looks excellent and cannot be built.
        """
        built = hexes["built_frac"].to_numpy()
        water = hexes["water_frac"].to_numpy()
        veg_headroom = np.clip(0.62 - hexes["ndvi"].to_numpy(), 0.0, None) / 0.62

        if intervention.key == "cool_roof":
            factor = built
        elif intervention.key == "canopy":
            factor = np.clip(1.0 - water, 0, 1) * veg_headroom
        elif intervention.key == "shade":
            factor = np.clip(built * 1.2, 0, 1) * (1 - water)
        elif intervention.key == "water":
            factor = np.clip(1.0 - built, 0, 1) * (1 - water)
        else:
            factor = np.ones_like(built)

        return np.clip(factor, 0.0, 1.0) * intervention.max_coverage
