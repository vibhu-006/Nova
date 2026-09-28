"""Surface indices and aggregation to H3 hexagons.

Everything upstream (real rasters or the synthetic generator) produces a
table of point observations. Everything downstream consumes H3 cells. This
module is the only place that knows how to get from one to the other.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:  # h3 v4
    import h3
    _latlng_to_cell = h3.latlng_to_cell
    _cell_to_latlng = h3.cell_to_latlng
    _cell_to_boundary = h3.cell_to_boundary
except AttributeError:  # pragma: no cover - h3 v3 fallback
    _latlng_to_cell = h3.geo_to_h3  # type: ignore[attr-defined]
    _cell_to_latlng = h3.h3_to_geo  # type: ignore[attr-defined]
    _cell_to_boundary = h3.h3_to_geo_boundary  # type: ignore[attr-defined]

from .config import H3_RESOLUTION

# Columns averaged over the points falling inside each hexagon.
_MEAN_COLS = (
    "lst_c",
    "ndvi",
    "ndbi",
    "albedo",
    "built_frac",
    "water_frac",
    "water_dist_km",
    "elevation_m",
    "sky_view_factor",
    "pop_density",
    "outdoor_worker_frac",
)


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b), guarded against divide-by-zero."""
    denom = a.astype(float) + b.astype(float)
    out = np.zeros_like(denom, dtype=float)
    np.divide(a - b, denom, out=out, where=np.abs(denom) > 1e-9)
    return np.clip(out, -1.0, 1.0)


def surface_indices(bands: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Derive vegetation, built-up and albedo proxies from Sentinel-2 bands.

    Expects surface-reflectance arrays keyed by band name (B02 blue, B03
    green, B04 red, B08 NIR, B11 SWIR1, B12 SWIR2), all on the same grid.
    """
    red, nir, swir1 = bands["B04"], bands["B08"], bands["B11"]

    ndvi = normalized_difference(nir, red)
    ndbi = normalized_difference(swir1, nir)
    ndwi = normalized_difference(bands["B03"], nir)

    # Liang (2001) narrowband-to-broadband albedo for Landsat/Sentinel optics.
    albedo = (
        0.356 * bands["B02"]
        + 0.130 * red
        + 0.373 * nir
        + 0.085 * swir1
        + 0.072 * bands["B12"]
        - 0.0018
    )
    return {
        "ndvi": ndvi,
        "ndbi": ndbi,
        "ndwi": ndwi,
        "albedo": np.clip(albedo, 0.0, 1.0),
        "water_frac": (ndwi > 0.2).astype(float),
    }


def brightness_temperature_to_celsius(st_band: np.ndarray) -> np.ndarray:
    """Landsat Collection-2 Level-2 surface temperature (ST_B10) to degrees C.

    C2 L2 ST products are scaled integers: K = DN * 0.00341802 + 149.0.
    """
    kelvin = st_band.astype(float) * 0.00341802 + 149.0
    return kelvin - 273.15


def to_hexes(points: pd.DataFrame, resolution: int = H3_RESOLUTION) -> pd.DataFrame:
    """Aggregate point observations to H3 cells.

    Cells backed by fewer than four observations are dropped: their means are
    too noisy to optimise against, and they are almost always slivers on the
    edge of the study area.
    """
    if points.empty:
        raise ValueError("no point observations to aggregate")

    df = points.copy()
    df["hex_id"] = [
        _latlng_to_cell(float(la), float(lo), resolution)
        for la, lo in zip(df["lat"].to_numpy(), df["lon"].to_numpy(), strict=True)
    ]

    present = [c for c in _MEAN_COLS if c in df.columns]
    agg = df.groupby("hex_id", as_index=False)[present].mean()
    counts = df.groupby("hex_id", as_index=False).size().rename(
        columns={"size": "n_obs"}
    )
    hexes = agg.merge(counts, on="hex_id")
    hexes = hexes[hexes["n_obs"] >= 4].reset_index(drop=True)

    centroids = [_cell_to_latlng(h) for h in hexes["hex_id"]]
    hexes["lat"] = [c[0] for c in centroids]
    hexes["lon"] = [c[1] for c in centroids]

    # Cell area at H3 resolution 9 is ~0.105 km^2.
    hexes["area_km2"] = 0.105
    hexes["population"] = hexes["pop_density"] * hexes["area_km2"]
    hexes["outdoor_workers"] = hexes["population"] * hexes["outdoor_worker_frac"]

    if "source" in points.columns:
        hexes["source"] = points["source"].iloc[0]

    return hexes


def hex_boundary(hex_id: str) -> list[list[float]]:
    """GeoJSON-ready [lon, lat] ring for one cell."""
    ring = [[float(lng), float(lat)] for lat, lng in _cell_to_boundary(hex_id)]
    ring.append(ring[0])
    return ring


def to_geojson(hexes: pd.DataFrame, properties: list[str] | None = None) -> dict:
    """FeatureCollection of hexagon polygons, ready for MapLibre."""
    properties = properties or [
        c for c in hexes.columns if c not in {"hex_id", "lat", "lon"}
    ]
    features = []
    for row in hexes.itertuples(index=False):
        d = row._asdict()
        props = {"hex_id": d["hex_id"]}
        for p in properties:
            v = d.get(p)
            if isinstance(v, (np.floating, float)):
                v = round(float(v), 4)
            elif isinstance(v, (np.integer,)):
                v = int(v)
            props[p] = v
        features.append(
            {
                "type": "Feature",
                "id": len(features),
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [hex_boundary(d["hex_id"])],
                },
                "properties": props,
            }
        )
    return {"type": "FeatureCollection", "features": features}
