"""Key numbers of the paper, recomputed directly from the models (rounded parameters of Appendix D).
The complete comparison with all quoted values is produced by reproduce/compare_to_paper.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from oppaths import pathways as pw
from oppaths.analysis import sign_change_time, taylor_coefficient
from oppaths.features import sample_dataset

ROOT = Path(__file__).resolve().parents[1]


def test_harmonic_coefficients(model_I, model_II, model_III):
    assert round(model_I.coefficient(), 3) == 0.412
    assert round(model_I.spectrum()[(0, 0)], 3) == 0.379
    assert round(model_II.coefficient(), 3) == 0.188
    assert round(model_III.coefficient(), 3) == 0.306


@pytest.mark.parametrize("name", ["I", "II", "III"])
def test_test_set_accuracy(name, model_I, model_II, model_III):
    m = dict(I=model_I, II=model_II, III=model_III)[name]
    n, y = sample_dataset(name, 20000, 22)
    assert np.all(y * m.output(n) > 0)


def test_dataset_I_first_entry(model_I):
    m = model_I
    by = pw.first_entry(m.generator_families, m.a0, m.w(), m.T, nt=401).by_generator()
    assert round(100 * by["D"], 1) == 77.8 and round(100 * by["X"], 1) == 21.6


@pytest.mark.slow
def test_dataset_I_pathways(model_I):
    m = model_I
    res = pw.operator_pathways(m.generator_families, m.a0, m.w(), m.T, tau=0.02, nt=201)
    top = pw.combine_mirror(pw.resolve_generators(res, m.generator_families), m.basis)[:4]
    assert [round(100 * p["value"], 2) for p in top] == [32.44, 31.56, 26.83, 13.88]


def test_dataset_II_pathway_families(model_II):
    m = model_II
    fe = pw.first_entry(m.generator_families, m.a0, m.w(), m.T, nt=401)
    X0 = m.basis.index("X0")
    by = fe.by(lambda g, P, Q: g if Q == X0 else "other")
    assert round(100 * by["ZZ"], 2) == 172.24 and round(100 * by["YY"], 2) == -71.23
    assert abs(by["ZZ"] / by["YY"] + m.couplings["ZZ"] / m.couplings["YY"]) < 1e-12     # exact ratio


def test_dataset_III_short_time(model_III):
    m = model_III
    w, a0, A = m.w(), m.a0, m.A
    assert all(abs(taylor_coefficient(A, a0, w, k)) < 1e-12 for k in (0, 1, 3, 5))       # odd orders vanish
    assert round(taylor_coefficient(A, a0, w, 2), 3) == -0.524
    assert 1.42 < sign_change_time(A, a0, w, 1.0, 1.8) < 1.43


def test_dataset_III_two_transition_pathways(model_III):
    m = model_III
    B = m.basis
    seq = [B.class_from_label(k) for k in ("y", "xz", "x^2y")]
    c = m.coefficient()
    v = {g: pw.class_pathway_value(m.generator_families, m.a0, m.w(), B.class_id, seq, list(g), m.T) / c
         for g in (("ZZ", "YY"), ("ZZ", "XX"), ("XX", "YY"))}
    assert [round(100 * x, 1) for x in v.values()] == [43.3, 11.8, 11.3]


def test_precomputed_results_match_paper():
    """All values in reproduce/paper_values.py that are available in results/ (see results/paper_comparison.md).
    Dataset III values are allowed to differ by the effect of rounding the couplings to three decimals."""
    import sys
    sys.path.insert(0, str(ROOT / "reproduce"))
    from compare_to_paper import lookup
    from paper_values import PAPER
    for sec, desc, paper, f, path, scale, tol in PAPER:
        p = ROOT / "results" / f"{f}.json"
        if not p.exists():
            pytest.skip("results not computed")
        try:
            val = scale * lookup(json.load(open(p)), path)
        except (KeyError, IndexError):
            continue
        rounding = 0.02 * abs(paper) + 0.01 if f == "dataset_III" else 0.0
        assert abs(val - paper) <= tol + rounding + 1e-12, (desc, paper, val)
