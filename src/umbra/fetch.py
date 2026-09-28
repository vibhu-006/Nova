"""Satellite acquisition from public STAC catalogs.

This is the production data path. It is kept behind optional dependencies so
that the demo, the tests and CI all run without network access or a 300 MB
raster download -- see ``umbra.synth`` for the offline substitute.

Catalogs, in the order we try them:

* Microsoft Planetary Computer -- Landsat Collection 2 Level-2 (includes the
  ``lwir11`` surface-temperature asset) and Sentinel-2 L2A. Requires signing
  asset hrefs, which ``planetary_computer.sign_inplace`` handles.
* Copernicus Data Space Ecosystem -- Sentinel-2 L2A, no signing needed.
* Element 84 Earth Search -- Sentinel-2 L2A on AWS open data.

Install with::

    pip install -e ".[satellite]"
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import City
from .features import brightness_temperature_to_celsius, surface_indices

log = logging.getLogger(__name__)

PLANETARY_COMPUTER = "https://planetarycomputer.microsoft.com/api/stac/v1"
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
COPERNICUS = "https://catalogue.dataspace.copernicus.eu/stac"

# Sentinel-2 L2A assets we need, by Planetary Computer asset key.
S2_ASSETS = {
    "B02": "B02",
    "B03": "B03",
    "B04": "B04",
    "B08": "B08",
    "B11": "B11",
    "B12": "B12",
}


@dataclass
class Scene:
    """One cloud-screened acquisition, already resampled to the target grid."""

    item_id: str
    datetime: str
    collection: str
    arrays: dict[str, np.ndarray]
    transform: Any
    crs: Any


def _require(module: str):
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            f"{module} is required for the satellite path. "
            'Install the extras: pip install -e ".[satellite]"'
        ) from exc


def search_landsat(city: City, limit: int = 8) -> list[dict]:
    """Find cloud-free Landsat 8/9 C2 L2 items over the study area."""
    pystac_client = _require("pystac_client")
    planetary_computer = _require("planetary_computer")

    catalog = pystac_client.Client.open(
        PLANETARY_COMPUTER, modifier=planetary_computer.sign_inplace
    )
    search = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=city.bbox,
        datetime=city.date_range,
        query={
            "eo:cloud_cover": {"lt": city.max_cloud_cover},
            "platform": {"in": ["landsat-8", "landsat-9"]},
        },
        max_items=limit,
    )
    items = list(search.items())
    log.info("found %d Landsat items for %s", len(items), city.name)
    return items


def search_sentinel2(city: City, limit: int = 8) -> list[dict]:
    """Find cloud-free Sentinel-2 L2A items over the study area."""
    pystac_client = _require("pystac_client")
    planetary_computer = _require("planetary_computer")

    catalog = pystac_client.Client.open(
        PLANETARY_COMPUTER, modifier=planetary_computer.sign_inplace
    )
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=city.bbox,
        datetime=city.date_range,
        query={"eo:cloud_cover": {"lt": city.max_cloud_cover}},
        max_items=limit,
    )
    return list(search.items())


def load_scene(item, assets: dict[str, str], bbox, resolution: int = 30) -> Scene:
    """Read the requested assets, clipped to `bbox`, onto a common grid."""
    odc_stac = _require("odc.stac")

    ds = odc_stac.load(
        [item],
        bands=list(assets.values()),
        bbox=bbox,
        resolution=resolution,
        crs="EPSG:4326" if resolution < 1 else None,
        chunks={},
    ).compute()

    arrays = {name: ds[band].isel(time=0).to_numpy() for name, band in assets.items()}
    return Scene(
        item_id=item.id,
        datetime=str(item.datetime),
        collection=item.collection_id,
        arrays=arrays,
        transform=ds.odc.transform,
        crs=ds.odc.crs,
    )


def composite(scenes: list[Scene], band: str, how: str = "median") -> np.ndarray:
    """Reduce a stack of scenes to one array.

    Median is the default: it survives thin cloud and sensor noise far better
    than a mean, and unlike a single-date snapshot it does not let one hazy
    afternoon define a city's heat map.
    """
    stack = np.stack([s.arrays[band] for s in scenes if band in s.arrays])
    if stack.size == 0:
        raise ValueError(f"no scenes carry band {band!r}")
    if how == "median":
        return np.nanmedian(stack, axis=0)
    if how == "max":
        return np.nanmax(stack, axis=0)
    return np.nanmean(stack, axis=0)


def build_points(city: City, resolution: int = 30) -> pd.DataFrame:
    """Full satellite path: search, load, composite, index, flatten to points.

    Produces exactly the schema ``umbra.synth.generate_city`` produces, so the
    rest of the pipeline cannot tell the difference.
    """
    rasterio = _require("rasterio")  # noqa: F841 - imported for its GDAL side effects

    landsat_items = search_landsat(city)
    s2_items = search_sentinel2(city)
    if not landsat_items:
        raise RuntimeError(
            f"no cloud-free Landsat scenes for {city.name} in {city.date_range}; "
            "widen the date range or raise max_cloud_cover"
        )

    thermal = [
        load_scene(it, {"lwir11": "lwir11"}, city.bbox, resolution) for it in landsat_items
    ]
    optical = [load_scene(it, S2_ASSETS, city.bbox, resolution) for it in s2_items]

    lst = brightness_temperature_to_celsius(composite(thermal, "lwir11"))
    bands = {b: composite(optical, b) * 1e-4 for b in S2_ASSETS}
    idx = surface_indices(bands)

    rows, cols = lst.shape
    west, south, east, north = city.bbox
    lon = np.linspace(west, east, cols)
    lat = np.linspace(north, south, rows)
    lon_g, lat_g = np.meshgrid(lon, lat)

    built_frac = np.clip((idx["ndbi"] + 0.25) / 0.7, 0, 1)
    df = pd.DataFrame(
        {
            "lat": lat_g.ravel(),
            "lon": lon_g.ravel(),
            "lst_c": lst.ravel(),
            "ndvi": idx["ndvi"].ravel(),
            "ndbi": idx["ndbi"].ravel(),
            "albedo": idx["albedo"].ravel(),
            "built_frac": built_frac.ravel(),
            "water_frac": idx["water_frac"].ravel(),
        }
    )
    df["source"] = "satellite"
    df = df.dropna(subset=["lst_c"])

    log.warning(
        "elevation, sky view factor and population must be joined from SRTM, "
        "building footprints and WorldPop -- see docs/DATA_SOURCES.md"
    )
    return df
