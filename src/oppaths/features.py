r"""Product-state encoding, real spherical harmonics and harmonic projection vectors (Appendix A of the paper).

For the identical product encoding rho(n) = (x)_i (I + n.sigma_i)/2 a Pauli string with p X, q Y and r Z factors has
expectation n_x^p n_y^q n_z^r. The learned response f(n) - b = sum_P a_P(T) n^{(p,q,r)(P)} is therefore a polynomial
of degree <= N and is expanded exactly in real spherical harmonics Y_{lm} with l <= N.

Real harmonics: Y_{l0} = Y_l^0, Y_{lm} = sqrt2 (-1)^m Re Y_l^m (m > 0), Y_{lm} = sqrt2 (-1)^m Im Y_l^{|m|} (m < 0), with the
Condon-Shortley phase in Y_l^m. Then Y_{1,0} ~ n_z, Y_{2,-1} ~ +n_y n_z and Y_{3,-3} ~ +(3 n_x^2 n_y - n_y^3).
"""
from __future__ import annotations

import numpy as np
from scipy.special import sph_harm_y

from .pauli import PauliBasis


def real_sph_harm(l: int, m: int, theta, phi):
    """Real orthonormal spherical harmonic ``Y_{lm}(theta, phi)`` (polar angle theta, azimuth phi)."""
    if m == 0:
        return np.real(sph_harm_y(l, 0, theta, phi))
    if m > 0:
        return np.sqrt(2) * (-1) ** m * np.real(sph_harm_y(l, m, theta, phi))
    return np.sqrt(2) * (-1) ** m * np.imag(sph_harm_y(l, -m, theta, phi))


def angles(n: np.ndarray):
    n = np.atleast_2d(n)
    return np.arccos(np.clip(n[:, 2], -1, 1)), np.arctan2(n[:, 1], n[:, 0])


def bloch(theta, phi) -> np.ndarray:
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1)


def monomials(n: np.ndarray, N: int) -> np.ndarray:
    """Matrix ``[s, (p,q,r)] = n_x^p n_y^q n_z^r`` (flattened in the class-index order of :class:`PauliBasis`)."""
    n = np.atleast_2d(n)
    e = np.arange(N + 1)
    X, Y, Z = n[:, 0, None] ** e, n[:, 1, None] ** e, n[:, 2, None] ** e
    return np.einsum("sp,sq,sr->spqr", X, Y, Z).reshape(len(n), -1)


class HarmonicProjector:
    r"""Projection of Pauli amplitudes onto real spherical harmonics, ``c_alpha = w_alpha^T a``.

    ``w_{alpha,P} = int dOmega Y_alpha(n) n^{(p,q,r)(P)}`` is evaluated with a product Gauss-Legendre x trapezoid rule
    that is exact for the polynomial degrees involved (<= 2N)."""

    def __init__(self, basis: PauliBasis, n_theta: int = 24, n_phi: int = 48):
        self.basis, self.N = basis, basis.N
        x, w = np.polynomial.legendre.leggauss(n_theta)
        ph = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
        TH, PH = np.meshgrid(np.arccos(x), ph, indexing="ij")
        self.nodes = bloch(TH, PH).reshape(-1, 3)
        self.weights = np.outer(w, np.full(n_phi, 2 * np.pi / n_phi)).ravel()
        self.lms = [(l, m) for l in range(self.N + 1) for m in range(-l, l + 1)]
        th, phi = angles(self.nodes)
        self._Yq = np.array([real_sph_harm(l, m, th, phi) for l, m in self.lms])            # (n_lm, n_quad)
        mon = monomials(self.nodes, self.N)                                                    # (n_quad, n_cls)
        W = (self._Yq * self.weights) @ mon                                                    # (n_lm, n_cls)
        W[np.abs(W) < 1e-13] = 0.0
        self._class_weights = W

    def class_weights(self, lm) -> np.ndarray:
        """Projection of every encoding-class monomial onto ``Y_lm`` (indexed by flat class id)."""
        return self._class_weights[self.lms.index(tuple(lm))]

    def w(self, lm, classes=None) -> np.ndarray:
        """Projection vector ``w_alpha`` over all Pauli strings; optionally restricted to a set of class ids."""
        w = self.class_weights(lm)[self.basis.class_id]
        if classes is not None:
            w = np.where(np.isin(self.basis.class_id, list(classes)), w, 0.0)
        return w

    def spectrum(self, a: np.ndarray) -> dict:
        """All harmonic coefficients ``{(l, m): c_lm}`` of the response ``sum_P a_P p_P(n)`` (bias excluded)."""
        cs = self.basis.class_sums(a).ravel()
        return {lm: float(v) for lm, v in zip(self.lms, self._class_weights @ cs)}

    def Y(self, n: np.ndarray, lms=None) -> np.ndarray:
        th, phi = angles(n)
        return np.array([real_sph_harm(l, m, th, phi) for l, m in (lms or self.lms)]).T


def response(basis: PauliBasis, a: np.ndarray, n: np.ndarray) -> np.ndarray:
    """``sum_P a_P Tr[P rho(n)]`` for Bloch vectors ``n`` (rows)."""
    return monomials(n, basis.N) @ basis.class_sums(a).ravel()


def input_power(spec: dict) -> float:
    return sum(v ** 2 for (l, m), v in spec.items() if l > 0)


def power_fraction(spec: dict, lm) -> float:
    """Fraction of the input-dependent harmonic power carried by ``lm``."""
    return spec[tuple(lm)] ** 2 / input_power(spec)


# ---------------------------------------------------------------------------------------------- datasets
def sample_dataset(name: str, size: int, seed: int):
    r"""Input states and labels of the three classification tasks (Sec. III and Appendix D).

    I  : y = sgn(n_z),  0.3 <= |n_z| <= 0.8, uniform azimuth (uniform on the sphere within the bands)
    II : y = sgn(n_y n_z),  n_z = +-1/sqrt2,  phi in [pi/4, 3pi/4] u [5pi/4, 7pi/4]
    III: y = sgn(sin 3phi),  |sin 3phi| >= 0.4,  n_perp >= 0.8 (uniform on the sphere within the region)
    Returns ``(n, y)`` with Bloch vectors as rows and labels in {-1, +1}."""
    rng = np.random.default_rng(seed)
    if name == "I":
        y = rng.choice([1, -1], size)
        nz = y * rng.uniform(0.3, 0.8, size)
        ph = rng.uniform(0, 2 * np.pi, size)
        return bloch(np.arccos(nz), ph), y
    if name == "II":
        y = rng.choice([1, -1], size)
        th = np.where(rng.random(size) < 0.5, np.pi / 4, 3 * np.pi / 4)
        I1 = rng.uniform(np.pi / 4, 3 * np.pi / 4, size)
        I2 = rng.uniform(5 * np.pi / 4, 7 * np.pi / 4, size)
        ph = np.where((y == 1) == (th < np.pi / 2), I1, I2)
        return bloch(th, ph), y
    if name == "III":
        out = []
        while sum(len(o) for o in out) < size:
            u = rng.uniform(-1, 1, 20000)
            ph = rng.uniform(0, 2 * np.pi, 20000)
            th = np.arccos(u)
            keep = (np.abs(np.sin(3 * ph)) >= 0.4) & (0.5 * np.sin(th) >= 0.4)
            out.append(np.c_[th[keep], ph[keep]])
        a = np.vstack(out)[:size]
        return bloch(a[:, 0], a[:, 1]), np.sign(np.sin(3 * a[:, 1])).astype(int)
    raise ValueError(name)


# Seeds used throughout: calibration (4000 states) and test (20000 states); Dataset III training set (4000 states).
SEEDS = dict(train=101, calibration=7, test=22)
