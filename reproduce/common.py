"""Shared helpers of the reproduction scripts."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oppaths.analysis import evaluate  # noqa: E402
from oppaths.features import SEEDS, sample_dataset  # noqa: E402
from oppaths.models import load_model  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def model(name):
    return load_model(name, ROOT / "models")


def datasets(name):
    """Calibration (4000 states, seed 7) and test (20000 states, seed 22) sets."""
    return sample_dataset(name, 4000, SEEDS["calibration"]), sample_dataset(name, 20000, SEEDS["test"])


def classification(m, data, bias=None):
    (nc, yc), (nt, yt) = data
    return evaluate(m.output(nc, 0.0), yc, m.output(nt, 0.0), yt, m.bias if bias is None else bias)


def node_tex(basis, i):
    """Pauli-string label used in the figures: single-site operators as X_0/Y_0/Z_0 (translated to the readout
    site), multi-site operators relative to the readout site with +-/mp for mirror pairs."""
    if basis.weight[i] == 1:
        return "$" + basis.pattern_tex(basis.pattern(i)) + "$"
    return "$" + basis.tex(i, pm=True).replace("{0}", "0") + "$"


def to_json(x):
    if isinstance(x, dict):
        return {(k if isinstance(k, str) else str(k)): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return to_json(x.tolist())
    return x


def save(name, data, optional=()):
    """Write results/<name>.json. Sections listed in ``optional`` that were not recomputed in this run (long
    searches behind command-line flags) are carried over from an existing results file."""
    path = RESULTS / f"{name}.json"
    if path.exists():
        old = json.load(open(path))
        for key in optional:
            if key not in data and key in old:
                data[key] = old[key]
    json.dump(to_json(data), open(path, "w"), indent=1)
    print(f"wrote {path.relative_to(ROOT)}")


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self, msg):
        print(f"[{time.time() - self.t0:6.1f}s] {msg}", flush=True)
