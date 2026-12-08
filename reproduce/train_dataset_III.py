"""Retrain the Dataset III classifier (Appendix D C) and compare with models/dataset_III.json.

Ansatz: eight translation-invariant Hamiltonian couplings, two single-site jump rates and the classical bias,
    H = sum_i [h_xx X_iX_{i+1} + h_yy Y_iY_{i+1} + h_xy X_iY_{i+1} + h_yx Y_iX_{i+1} + h_zz Z_iZ_{i+1}
               + h_xz X_iZ_{i+1} + h_yz Y_iZ_{i+1} + h_z Z_i],     jumps sqrt(j1)(X_i + iY_i), sqrt(j2)(X_i - iY_i),
with fixed readout M = Y_0/2 and T = 2. L-BFGS-B on the smooth signed-margin loss (gamma = 0.05, tau = 0.01) over
4000 training states (seed 101), initialized at h_yy = 0.75, h_zz = 0.875 and all other parameters zero. Couplings with
|h| < 0.005 are then set to zero, which yields the three-parameter XYZ model of the paper.

Usage:  python reproduce/train_dataset_III.py          (about 5-15 minutes)
Writes results/train_dataset_III.json.
"""
import json
import time
from pathlib import Path

import numpy as np

from oppaths.features import SEEDS, sample_dataset
from oppaths.models import (basis_for, dissipator_generator, hamiltonian_generator, local_operator, load_model,
                            translated_sum)
from oppaths.training import LinearGeneratorModel

ROOT = Path(__file__).resolve().parents[1]
N, T = 6, 2.0
TERMS = dict(h_xx={"X0X1": 1}, h_yy={"Y0Y1": 1}, h_xy={"X0Y1": 1}, h_yx={"Y0X1": 1}, h_zz={"Z0Z1": 1},
             h_xz={"X0Z1": 1}, h_yz={"Y0Z1": 1}, h_z={"Z0": 1})
JUMPS = dict(j1={"X0": 1, "Y0": [0, 1]}, j2={"X0": 1, "Y0": [0, -1]})


def unit_generators():
    B = basis_for(N)
    U = {k: hamiltonian_generator(translated_sum(t, N), B) for k, t in TERMS.items()}
    for k, t in JUMPS.items():
        U[k] = dissipator_generator([local_operator(t, N, s) for s in range(N)], B)
    return U


def main():
    t0 = time.time()
    B = basis_for(N)
    U = unit_generators()
    model = LinearGeneratorModel(B, U, B.vector({"Y0": 0.5}), T)
    n, y = sample_dataset("III", 4000, SEEDS["train"])
    keys = list(U) + ["bias"]
    p0 = np.zeros(len(keys)); p0[keys.index("h_yy")], p0[keys.index("h_zz")] = 0.75, 0.875
    bounds = [(-2.0, 2.0)] * 8 + [(0.0, 0.2)] * 2 + [(-0.5, 0.5)]
    res = model.fit(p0, bounds, n, y)
    params = dict(zip(keys, map(float, res.x)))
    truncated = {k: (v if (k == "bias" or abs(v) >= 0.005) else 0.0) for k, v in params.items()}
    paper = load_model("III", ROOT / "models")
    out = dict(trained=params, loss=float(res.fun), iterations=int(res.nit), truncated=truncated,
               paper=dict(h_xx=paper.couplings["XX"], h_yy=paper.couplings["YY"], h_zz=paper.couplings["ZZ"],
                          bias=paper.bias),
               agreement_3_decimals=all(round(truncated[k], 3) == round(v, 3) for k, v in
                                        dict(h_xx=paper.couplings["XX"], h_yy=paper.couplings["YY"],
                                             h_zz=paper.couplings["ZZ"]).items()),
               seconds=time.time() - t0)
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results" / "train_dataset_III.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
