# Project summary — 150 words

Submitted in the "Project Summary" field on Unstop. Word count is checked by
`scripts/check_summary.py` and must be exactly 150.

---

Extreme heat is the deadliest climate hazard in South Asia and the Gulf, yet
the people most exposed — outdoor labourers, vendors, informal-settlement
residents — are absent from the data cities plan with. Heat maps show where it
is hot, not where to spend. UMBRA turns free satellite imagery into a costed
cooling plan. We derive land surface temperature from Landsat thermal bands
and vegetation, built-up and albedo indices from Sentinel-2, aggregate them
onto 100-metre hexagons, and train a monotone gradient-boosted model
predicting temperature from urban surface morphology. Because it is learned,
it answers counterfactuals: how much would this block cool if canopy cover
tripled? We convert temperature to WBGT heat stress, weight by residents and
outdoor workers, then optimise under budget, ranking interventions by degrees
cooled per person per rupee. The output is a costed map officers can act on.
Spatial-block holdout MAE: 0.84 °C. Stack: Python, LightGBM, H3, FastAPI,
MapLibre.
