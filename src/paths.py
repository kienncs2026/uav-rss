"""Paths shared by the simulations and the independent data checks."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "inputs"
RESULTS = Path(os.environ.get("RSS_RESULTS", ROOT / "results")).resolve()
PROOFS = RESULTS / "cells"
RADIAL = RESULTS / "radial_design"
IDENTIFICATION = RESULTS / "identifiability"
BAYES = RESULTS / "bayesian"
ENERGY = RESULTS / "energy"
FIELD = RESULTS / "field"
PROCESSED = FIELD
PAPER = RESULTS / "data"
MULTI = RESULTS / "multi_device"
FIGURES = RESULTS / "figures"
