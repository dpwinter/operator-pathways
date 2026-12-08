r"""Classifier evaluation, short-time expansions, interventions and the product-state mean-field comparison."""
from __future__ import annotations

from math import factorial

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.sparse.linalg import expm_multiply

from .features import HarmonicProjector, angles, real_sph_harm


# ============================================================================================= classification
def best_bias(f: np.ndarray, y: np.ndarray):
    """Bias b maximizing the accuracy of sgn(f + b) (ties broken by the larger minimum signed margin).
    Returns ``(accuracy, b, min_margin)``."""
    order = np.argsort(f)
    fs, ys = f[order], y[order]
    cand = np.r_[fs[0] - 1, (fs[:-1] + fs[1:]) / 2, fs[-1] + 1]
    neg_below = np.r_[0, np.cumsum(ys == -1)]
    pos_above = np.r_[np.cumsum((ys == 1)[::-1])[::-1], 0]
    correct = neg_below + pos_above
    best = np.flatnonzero(correct == correct.max())
    margins = [np.min(y * (f - cand[k])) for k in best]
    k = best[int(np.argmax(margins))]
    return correct[k] / len(y), float(-cand[k]), float(max(margins))


def scores(f: np.ndarray, y: np.ndarray) -> dict:
    """Accuracy and signed margins y f of a continuous output that already includes the bias."""
    m = y * f
    return dict(accuracy=float(np.mean(m > 0)), errors=int(np.sum(m <= 0)), min_margin=float(m.min()),
                p05_margin=float(np.percentile(m, 5)))


def evaluate(f_cal, y_cal, f_test, y_test, bias: float) -> dict:
    """Test accuracy at the given bias and after recalibrating the bias on the calibration set."""
    _, b_cal, _ = best_bias(f_cal, y_cal)
    return dict(fixed_bias=scores(f_test + bias, y_test), recalibrated=dict(bias=b_cal, **scores(f_test + b_cal, y_test)))


def harmonic_response(spec: dict, keep, n: np.ndarray) -> np.ndarray:
    th, ph = angles(n)
    return sum(spec[lm] * real_sph_harm(*lm, th, ph) for lm in keep)


# ============================================================================================= expansions
def taylor_coefficient(A, a0, w, k: int) -> float:
    """k-th order term of c(T) = w^T e^{TA} a0 = sum_k T^k w^T A^k a0 / k!  (returns w^T A^k a0 / k!)."""
    v = np.asarray(a0, float)
    for _ in range(k):
        v = A @ v
    return float(w @ v) / factorial(k)


def coefficient_vs_time(A, a0, w, ts) -> np.ndarray:
    return np.array([float(w @ expm_multiply(t * A, a0)) for t in ts])


def sign_change_time(A, a0, w, lo: float, hi: float) -> float:
    return brentq(lambda t: float(w @ expm_multiply(t * A, a0)), lo, hi, xtol=1e-10)


# ============================================================================================= mean field
def meanfield_xyz(hxx: float, hyy: float, hzz: float, T: float, n: np.ndarray) -> np.ndarray:
    r"""Translation-invariant product-state mean field of the XYZ ring (Appendix D G), in Bloch coordinates
    dn_x/dt = 4(h_yy - h_zz) n_y n_z (cyclic), n(0) = n. Returns n(T) for every row of ``n``."""
    n = np.atleast_2d(n)
    k = len(n)

    def rhs(_, v):
        x, y, z = v[:k], v[k:2 * k], v[2 * k:]
        return np.r_[4 * (hyy - hzz) * y * z, 4 * (hzz - hxx) * x * z, 4 * (hxx - hyy) * x * y]

    sol = solve_ivp(rhs, (0, T), n.T.ravel(), method="DOP853", rtol=1e-12, atol=1e-13)
    return sol.y[:, -1].reshape(3, k).T


def meanfield_spectrum(hxx, hyy, hzz, T, projector: HarmonicProjector, lmax: int = 40, n_theta: int = 64,
                       n_phi: int = 128, component: int = 1, scale: float = 0.5) -> dict:
    """Real-harmonic spectrum of the mean-field response ``scale * n_component(T)`` up to degree ``lmax``."""
    x, wts = np.polynomial.legendre.leggauss(n_theta)
    ph = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    TH, PH = np.meshgrid(np.arccos(x), ph, indexing="ij")
    nodes = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1).reshape(-1, 3)
    W = np.outer(wts, np.full(n_phi, 2 * np.pi / n_phi)).ravel()
    f = scale * meanfield_xyz(hxx, hyy, hzz, T, nodes)[:, component]
    th, phi = TH.ravel(), PH.ravel()
    return {(l, m): float(real_sph_harm(l, m, th, phi) @ (f * W)) for l in range(lmax + 1) for m in range(-l, l + 1)}


# ============================================================================================= azimuthal order
def charge_sectors(basis, a: np.ndarray) -> dict:
    """Split an observable (Pauli vector) into sectors of fixed |q|, q = s_row - s_col with s the eigenvalue of
    sum_i Z_i / 2. On product inputs the sector |q| has input dependence of azimuthal order |m| = |q| (rotations
    about z act as phases e^{i q phi}). Returns {|q|: Pauli vector}."""
    N, D = basis.N, basis.hilbert_dim
    s = np.array([sum(1 - 2 * ((i >> (N - 1 - k)) & 1) for k in range(N)) / 2 for i in range(D)])
    Q = np.abs(s[:, None] - s[None, :]).astype(int)
    O = basis.operator(a)
    out = {}
    for q in np.unique(Q):
        Oq = np.where(Q == q, O, 0)
        if np.any(np.abs(Oq) > 1e-15):
            out[int(q)] = np.real(basis.coefficients(Oq))
    return out
