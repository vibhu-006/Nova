"""UMBRA — Urban Microclimate Budgeting & Risk Atlas.

Turns free satellite imagery into a costed, population-weighted urban
cooling plan.

Pipeline
--------
    fetch     Landsat 8/9 ST + Sentinel-2 L2A via public STAC catalogs
    features  rasters -> surface indices -> H3 hexagons
    model     LightGBM surrogate  LST ~ f(surface morphology)
    risk      LST -> WBGT heat stress, weighted by human exposure
    optimize  budget-constrained selection of cooling interventions
"""

__version__ = "0.1.0"
__all__ = ["config", "fetch", "features", "model", "risk", "optimize", "synth"]
