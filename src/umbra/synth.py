"""Synthetic city generator.

The real pipeline reads Landsat and Sentinel-2 from public STAC catalogs
(``umbra.fetch``). That needs network access, a few hundred megabytes of
GeoTIFFs and about ten minutes. For development, CI, and for a demo that
must not depend on a conference wifi connection, this module fabricates a
physically plausible city with the same schema.

The generator deliberately includes a *latent* anthropogenic heat field
that is never exposed as a model feature. Without it the surrogate would
be learning a function it had been handed in closed form, and the reported
error would be meaningless. With it, the model faces genuine irreducible
uncertainty and the validation MAE means something.

Synthetic output is always tagged ``source="synthetic"`` so it can never be
mistaken for observed data downstream.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import City

# Coefficients of the generative surface-energy-balance caricature. These are
# the "ground truth" the surrogate has to rediscover from data alone.
_TRUE = {
    "intercept": 36.4,
    "built_frac": 9.1,
    "ndvi": -8.4,
    "albedo": -15.2,
    "water_frac": -7.6,
    "sky_view_factor": -2.9,
    "elevation_m": -0.0075,
    "water_dist_km": 0.34,
}

# Standard deviation (deg C) of the latent anthropogenic heat field. This is
# the irreducible error the surrogate cannot reach, and it is what makes the
# reported MAE a real number rather than a tautology. Published LST surrogate
# studies land around 1.0-1.8 C; we target the middle of that band.
_ANTHROPOGENIC_SD_C = 1.55


def _blobs(
    xx: np.ndarray,
    yy: np.ndarray,
    rng: np.random.Generator,
    n: int,
    spread: float,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Sum of `n` randomly placed isotropic Gaussian bumps on the unit square."""
    field = np.zeros_like(xx, dtype=float)
    for _ in range(n):
        cx, cy = rng.uniform(0.08, 0.92, size=2)
        sx = spread * rng.uniform(0.6, 1.5)
        sy = spread * rng.uniform(0.6, 1.5)
        field += amplitude * np.exp(
            -(((xx - cx) ** 2) / (2 * sx**2) + ((yy - cy) ** 2) / (2 * sy**2))
        )
    return field


def _corridors(xx: np.ndarray, yy: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """Linear high-imperviousness features standing in for arterial roads."""
    field = np.zeros_like(xx, dtype=float)
    for _ in range(n):
        theta = rng.uniform(0, np.pi)
        offset = rng.uniform(0.15, 0.85)
        width = rng.uniform(0.012, 0.028)
        dist = np.abs(np.cos(theta) * (xx - offset) + np.sin(theta) * (yy - offset))
        field += np.exp(-(dist**2) / (2 * width**2))
    return field


def generate_city(
    city: City,
    grid: int = 220,
    seed: int = 20261114,
) -> pd.DataFrame:
    """Generate a grid of synthetic surface observations for `city`.

    Returns one row per grid point with the same columns the real raster
    pipeline produces, so everything downstream is source-agnostic.
    """
    rng = np.random.default_rng(seed)
    west, south, east, north = city.bbox

    u = np.linspace(0, 1, grid)
    xx, yy = np.meshgrid(u, u)
    lon = west + xx * (east - west)
    lat = south + yy * (north - south)

    # --- urban form -------------------------------------------------------
    core = np.exp(-(((xx - 0.5) ** 2 + (yy - 0.48) ** 2) / (2 * 0.19**2)))
    subcentres = _blobs(xx, yy, rng, n=5, spread=0.085, amplitude=0.75)
    roads = _corridors(xx, yy, rng, n=7)
    urban = 1.25 * core + 0.85 * subcentres + 0.45 * roads
    urban += 0.10 * rng.normal(size=xx.shape)
    urban = _smooth(urban, 2)

    built_frac = np.clip((urban - 0.18) / 1.65, 0.0, 1.0) ** 0.85

    # --- green and blue space --------------------------------------------
    parks = _blobs(xx, yy, rng, n=9, spread=0.048, amplitude=1.0)
    parks = _smooth(parks, 1)
    lake = np.exp(
        -(((xx - 0.735) ** 2) / (2 * 0.052**2) + ((yy - 0.30) ** 2) / (2 * 0.038**2))
    )
    water_frac = np.clip((lake - 0.45) * 2.6, 0.0, 1.0)

    peri_urban_green = np.clip(1.0 - built_frac, 0.0, 1.0)
    ndvi = (
        0.12
        + 0.55 * peri_urban_green
        + 0.42 * np.clip(parks - 0.30, 0.0, None)
        - 0.10 * water_frac
        + 0.035 * rng.normal(size=xx.shape)
    )
    ndvi = np.clip(_smooth(ndvi, 1), -0.12, 0.88)
    ndvi = np.where(water_frac > 0.5, -0.08, ndvi)

    # Built-up index is strongly anti-correlated with NDVI but not identical.
    ndbi = np.clip(
        0.42 * built_frac - 0.55 * ndvi + 0.09 + 0.03 * rng.normal(size=xx.shape),
        -0.55,
        0.55,
    )

    # Dense informal roofing is dark; planned commercial roofs are brighter.
    roof_brightness = _smooth(rng.normal(size=xx.shape), 3)
    albedo = np.clip(
        0.155
        + 0.075 * built_frac * (roof_brightness * 0.9 + 0.35)
        + 0.045 * ndvi
        + 0.012 * rng.normal(size=xx.shape),
        0.05,
        0.62,
    )
    albedo = np.where(water_frac > 0.5, 0.07, albedo)

    # --- terrain ----------------------------------------------------------
    elevation_m = (
        720.0
        + 46.0 * _smooth(rng.normal(size=xx.shape), 6)
        + 18.0 * (yy - 0.5)
    )

    # Sky view factor: open near parks and water, occluded in dense cores.
    sky_view_factor = np.clip(
        0.94 - 0.42 * built_frac - 0.10 * _smooth(rng.normal(size=xx.shape), 2),
        0.18,
        0.99,
    )

    water_dist_km = _distance_to_water_km(water_frac, city, grid)

    # --- exposure ---------------------------------------------------------
    pop_density = np.clip(
        26_000 * built_frac**1.7
        * (0.55 + 0.9 * _smooth(rng.uniform(size=xx.shape), 3))
        - 300 * ndvi,
        0.0,
        55_000.0,
    )
    pop_density = np.where(water_frac > 0.5, 0.0, pop_density)

    # Share of residents in outdoor occupations: construction fringes,
    # markets and transit corridors, not the leafy core.
    outdoor_worker_frac = np.clip(
        0.11
        + 0.20 * roads / (roads.max() + 1e-9)
        + 0.16 * np.clip(0.55 - ndvi, 0, None)
        + 0.05 * rng.normal(size=xx.shape),
        0.02,
        0.52,
    )

    # --- land surface temperature ----------------------------------------
    # Latent anthropogenic heat: traffic, air-conditioning exhaust, industry.
    # Never handed to the model; this is the irreducible error term. It is
    # spatially correlated at roughly half a kilometre, so it survives both
    # H3 aggregation and spatial-block validation -- exactly like the real
    # unobserved drivers it stands in for.
    anthropogenic = _smooth_to_sd(
        rng.normal(size=xx.shape), radius=4, sd=_ANTHROPOGENIC_SD_C
    ) * (0.45 + 0.85 * built_frac)

    lst = (
        _TRUE["intercept"]
        + _TRUE["built_frac"] * built_frac
        + _TRUE["ndvi"] * ndvi
        + _TRUE["albedo"] * (albedo - 0.18)
        + _TRUE["water_frac"] * water_frac
        + _TRUE["sky_view_factor"] * (1.0 - sky_view_factor)
        + _TRUE["elevation_m"] * (elevation_m - 720.0)
        + _TRUE["water_dist_km"] * np.clip(water_dist_km, 0, 6)
        + anthropogenic
        + 0.55 * rng.normal(size=xx.shape)
    )

    df = pd.DataFrame(
        {
            "lat": lat.ravel(),
            "lon": lon.ravel(),
            "lst_c": lst.ravel(),
            "ndvi": ndvi.ravel(),
            "ndbi": ndbi.ravel(),
            "albedo": albedo.ravel(),
            "built_frac": built_frac.ravel(),
            "water_frac": water_frac.ravel(),
            "water_dist_km": water_dist_km.ravel(),
            "elevation_m": elevation_m.ravel(),
            "sky_view_factor": sky_view_factor.ravel(),
            "pop_density": pop_density.ravel(),
            "outdoor_worker_frac": outdoor_worker_frac.ravel(),
        }
    )
    df["source"] = "synthetic"
    return df


def _smooth(field: np.ndarray, radius: int) -> np.ndarray:
    """Cheap separable box blur; avoids a scipy dependency in the hot path."""
    if radius <= 0:
        return field
    out = field.astype(float, copy=True)
    k = 2 * radius + 1
    kernel = np.ones(k) / k
    for axis in (0, 1):
        out = np.apply_along_axis(
            lambda m: np.convolve(m, kernel, mode="same"), axis, out
        )
    return out


def _smooth_to_sd(field: np.ndarray, radius: int, sd: float) -> np.ndarray:
    """Smooth, then rescale to a target standard deviation.

    Box blurring white noise shrinks its amplitude by roughly the square root
    of the kernel area. Rescaling afterwards is the difference between a
    latent field that genuinely limits model skill and one that quietly
    vanishes, leaving an implausibly perfect validation score.
    """
    out = _smooth(field.astype(float), radius)
    out -= out.mean()
    current = out.std()
    if current < 1e-12:
        return out
    return out * (sd / current)


def _distance_to_water_km(
    water_frac: np.ndarray, city: City, grid: int
) -> np.ndarray:
    """Euclidean distance from each cell to the nearest water pixel, in km."""
    west, south, east, north = city.bbox
    # approximate metric scale of one grid step
    mean_lat = np.deg2rad((south + north) / 2)
    dx_km = (east - west) / grid * 111.32 * np.cos(mean_lat)
    dy_km = (north - south) / grid * 110.57

    ys, xs = np.nonzero(water_frac > 0.5)
    if len(ys) == 0:
        return np.full(water_frac.shape, 12.0)

    yy, xx = np.indices(water_frac.shape)
    # Water bodies here are compact, so a single-pass distance to the set of
    # water pixels is affordable and exact.
    best = np.full(water_frac.shape, np.inf)
    step = max(1, len(ys) // 400)
    for y0, x0 in zip(ys[::step], xs[::step], strict=True):
        d = np.hypot((yy - y0) * dy_km, (xx - x0) * dx_km)
        np.minimum(best, d, out=best)
    return np.clip(best, 0.0, 25.0)
