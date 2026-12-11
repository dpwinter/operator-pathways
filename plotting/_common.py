"""Shared helpers of the plotting scripts (read results/*.json, write figures/*.pdf)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oppaths import plotstyle  # noqa: E402,F401

FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
STEP = {"X": "$X$", "Z": "$Z$", "XX": "$XX$", "YY": "$YY$", "ZZ": "$ZZ$", "D": "D"}


UNROUNDED = "--unrounded" in sys.argv     # Dataset III figures from the unrounded couplings (as in the paper)


def results(name):
    if name == "dataset_III" and UNROUNDED:
        name = "dataset_III_unrounded"
    path = ROOT / "results" / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: run reproduce/{name}.py first")
    return json.load(open(path))


def spectrum_dict(res):
    return {tuple(int(x) for x in k.split(",")): v for k, v in res["spectrum"].items()}
