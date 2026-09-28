"""Configuration: study areas, H3 resolution, intervention catalogue.

Every coefficient that touches a physical claim is declared here with a
source, so the numbers on the pitch deck can be traced back to a paper
rather than to a hunch.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("UMBRA_DATA_DIR", REPO_ROOT / "data"))
CONFIG_DIR = REPO_ROOT / "config"

# H3 resolution 9: ~0.105 km^2 per cell, ~174 m edge length.
# Fine enough to separate a park from the street beside it, coarse enough
# that a mid-size city stays under ~2000 cells and renders at 60 fps.
H3_RESOLUTION = 9


@dataclass(frozen=True)
class City:
    """A study area."""

    key: str
    name: str
    country: str
    # bounding box in degrees: (west, south, east, north)
    bbox: tuple[float, float, float, float]
    # dry-season window with reliable cloud-free thermal scenes
    date_range: str = "2025-03-01/2025-05-31"
    max_cloud_cover: int = 10
    currency: str = "INR"
    # currency units per USD, for reporting intervention cost only
    fx_per_usd: float = 88.0

    @property
    def centroid(self) -> tuple[float, float]:
        west, south, east, north = self.bbox
        return ((south + north) / 2.0, (west + east) / 2.0)


def _load_cities() -> dict[str, City]:
    path = CONFIG_DIR / "cities.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    out: dict[str, City] = {}
    for key, spec in raw.items():
        out[key] = City(key=key, bbox=tuple(spec.pop("bbox")), **spec)
    return out


CITIES: dict[str, City] = _load_cities()
DEFAULT_CITY = "mysuru"


def get_city(key: str | None = None) -> City:
    key = key or DEFAULT_CITY
    if key not in CITIES:
        known = ", ".join(sorted(CITIES)) or "none configured"
        raise KeyError(f"unknown city {key!r}; known cities: {known}")
    return CITIES[key]


# --------------------------------------------------------------------------
# Intervention catalogue
# --------------------------------------------------------------------------
# `deltas` are the changes an intervention makes to the *surface* features
# the LST model was trained on. The temperature response is NOT hard-coded
# here -- it is whatever the trained model predicts when these feature
# changes are applied. That is the whole point of learning a surrogate.
#
# Costs are order-of-magnitude figures per H3 cell (~10.5 ha) and MUST be
# replaced with municipal schedule-of-rates before any real deployment.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Intervention:
    key: str
    label: str
    description: str
    # feature -> additive change, clipped to the feature's valid range
    deltas: dict[str, float]
    cost_per_cell_usd: float
    # Mobilisation: tendering, site establishment, supervision, defect
    # liability. Incurred once per treated cell regardless of size. Without
    # it the optimiser discovers that treating 0.4% of a cell for a few
    # hundred rupees has a spectacular benefit-to-cost ratio and fills the
    # plan with projects no engineer would ever mobilise for.
    fixed_cost_usd: float = 0.0
    # Smallest deployable share of a cell. Below this it is not a project.
    min_coverage: float = 0.15
    # fraction of a cell that can realistically be treated
    max_coverage: float = 1.0
    source: str = ""


INTERVENTIONS: tuple[Intervention, ...] = (
    Intervention(
        key="canopy",
        label="Street tree canopy",
        description=(
            "Plant and maintain broadleaf street trees along road reserves "
            "and open plots, raising vegetation cover."
        ),
        deltas={"ndvi": 0.22, "albedo": 0.01, "built_frac": -0.04},
        cost_per_cell_usd=41_000.0,
        fixed_cost_usd=7_500.0,
        min_coverage=0.15,
        max_coverage=0.85,
        source=(
            "Canopy cooling magnitude is learned from the city's own pixels; "
            "cost from municipal avenue-plantation unit rates plus three "
            "years of establishment maintenance."
        ),
    ),
    Intervention(
        key="cool_roof",
        label="Cool / high-albedo roofing",
        description=(
            "Apply high-solar-reflectance coating to flat roofs across the "
            "cell's built footprint."
        ),
        deltas={"albedo": 0.26},
        cost_per_cell_usd=17_500.0,
        fixed_cost_usd=4_000.0,
        min_coverage=0.20,
        max_coverage=0.9,
        source="Albedo uplift typical of white elastomeric roof coatings.",
    ),
    Intervention(
        key="shade",
        label="Engineered shade structures",
        description=(
            "Fabric or PV shade canopies over transit stops, markets and "
            "construction staging areas."
        ),
        deltas={"albedo": 0.08, "built_frac": -0.02, "ndvi": 0.03},
        cost_per_cell_usd=26_000.0,
        fixed_cost_usd=9_000.0,
        min_coverage=0.12,
        max_coverage=0.35,
        source="Targets exposure directly rather than ambient temperature.",
    ),
    Intervention(
        key="water",
        label="Water body / retention pond",
        description=(
            "Restore or construct open water with associated riparian "
            "planting."
        ),
        deltas={"water_frac": 0.12, "ndvi": 0.10, "built_frac": -0.08},
        cost_per_cell_usd=95_000.0,
        fixed_cost_usd=35_000.0,
        min_coverage=0.18,
        max_coverage=0.25,
        source=(
            "Evaporative cooling; high capital cost, significant land "
            "acquisition, long lead time."
        ),
    ),
)

INTERVENTIONS_BY_KEY = {iv.key: iv for iv in INTERVENTIONS}

# Valid range for each surface feature, used to clip counterfactuals.
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "ndvi": (-0.2, 0.9),
    "ndbi": (-0.6, 0.6),
    "albedo": (0.03, 0.75),
    "built_frac": (0.0, 1.0),
    "water_frac": (0.0, 1.0),
    "water_dist_km": (0.0, 25.0),
    "pop_density": (0.0, 60_000.0),
}

# Features fed to the LST surrogate.
MODEL_FEATURES: tuple[str, ...] = (
    "ndvi",
    "ndbi",
    "albedo",
    "built_frac",
    "water_frac",
    "water_dist_km",
    "elevation_m",
    "sky_view_factor",
)

# --------------------------------------------------------------------------
# Heat-stress and exposure constants
# --------------------------------------------------------------------------

# Land surface temperature is not air temperature. This linear transfer is a
# placeholder calibration; replace with a local LST->Ta regression fitted on
# weather-station observations before making operational claims.
LST_TO_AIR_INTERCEPT = 12.4
LST_TO_AIR_SLOPE = 0.56

# Relative humidity (%) used for the WBGT reference scenario. Replace with an
# hourly feed (Open-Meteo, IMD, NCM) in production.
REFERENCE_RH_PCT = 46.0

# Simplified outdoor WBGT thresholds (deg C) for heavy continuous work,
# after ISO 7243 / NIOSH occupational guidance.
WBGT_THRESHOLDS: dict[str, float] = {
    "safe": 25.0,
    "caution": 28.0,
    "high": 30.0,
    "extreme": 32.0,
}

# Weight applied to the share of a cell's population working outdoors.
# Outdoor workers accrue far more exposure-hours than the general population.
OUTDOOR_WORKER_WEIGHT = 3.2
