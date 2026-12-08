r"""Training of a translation-invariant classifier with exact costate gradients.

For a generator A(theta) = sum_k theta_k A_k (Hamiltonian couplings and jump rates enter linearly) and the output
f(n_i) = sum_P a_P(T) p_P(n_i) + b, the gradient of any loss L(f) follows from the costate identity of Appendix A D:

    dL/dtheta_k = int_0^T lambda_g(t)^T A_k a(t) dt,     lambda_g(t) = e^{(T-t)A^T} g,    g_P = sum_i dL/df_i p_P(n_i).

This is the same feature-conditioned costate used in the mechanistic analysis, with the harmonic projection vector
replaced by the loss-weighted input features of the training set.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import expm_multiply

from .costate import TimeGrid
from .features import monomials
from .pauli import PauliBasis


def smooth_margin_loss(f, y, gamma=0.05, tau=0.01):
    """L = mean tau softplus((gamma - y f)/tau); returns (value, dL/df)."""
    z = (gamma - y * f) / tau
    val = tau * np.mean(np.logaddexp(0, z))
    sig = np.exp(-np.logaddexp(0, -z))
    return float(val), -y * sig / len(f)


class LinearGeneratorModel:
    """Classifier with generator sum_k theta_k A_k, fixed readout a0, evolution time T and trainable bias."""

    def __init__(self, basis: PauliBasis, unit_generators: dict, a0, T: float, nt: int = 41):
        self.basis, self.keys = basis, list(unit_generators)
        self.U = [unit_generators[k].tocsr() for k in self.keys]
        self.a0, self.T, self.grid = np.asarray(a0, float), float(T), TimeGrid(T, nt)

    def generator(self, theta):
        return sum(t * U for t, U in zip(theta, self.U) if t != 0).tocsr()

    def loss_and_grad(self, params, n, y, mon=None, **loss_kw):
        """``params`` = couplings/rates in ``self.keys`` order followed by the bias."""
        theta, b = params[:-1], params[-1]
        mon = monomials(n, self.basis.N) if mon is None else mon
        A = self.generator(theta)
        a = expm_multiply(A, self.a0, start=0, stop=self.T, num=self.grid.nt, endpoint=True)
        f = mon @ self.basis.class_sums(a[-1]).ravel() + b
        val, dLdf = smooth_margin_loss(f, y, **loss_kw)
        g = (mon.T @ dLdf)[self.basis.class_id]
        lam = expm_multiply(A.T.tocsr(), g, start=0, stop=self.T, num=self.grid.nt, endpoint=True)[::-1]
        grad = [self.grid.integrate(np.einsum("tp,tp->t", lam, (U @ a.T).T)) for U in self.U]
        return val, np.r_[grad, dLdf.sum()], f

    def fit(self, params0, bounds, n, y, maxiter=500, **loss_kw):
        mon = monomials(n, self.basis.N)
        fg = lambda p: self.loss_and_grad(p, n, y, mon, **loss_kw)[:2]
        return minimize(fg, np.asarray(params0, float), jac=True, method="L-BFGS-B", bounds=bounds,
                        options=dict(maxiter=maxiter, ftol=1e-13, gtol=1e-9))
