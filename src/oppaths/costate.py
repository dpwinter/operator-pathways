r"""Feature-conditioned costates, operator contributions, directed transfers and operator currents (Sec. II B-C).

    a(t) = e^{tA} a(0),     lambda_alpha(t) = e^{(T-t)A^T} w_alpha,     pi_{alpha,P}(t) = a_P(t) lambda_{alpha,P}(t),
    F^{(j)}_{alpha,Q->P}(t) = lambda_{alpha,P}(t) A^{(j)}_{PQ} a_Q(t),     J^{(j)}_{Q->P} = F^{(j)}_{Q->P} - F^{(j)}_{P->Q}.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply


class TimeGrid:
    """Uniform grid on [0, T] with composite Simpson weights (``nt`` must be odd)."""

    def __init__(self, T: float, nt: int = 201):
        if nt % 2 == 0:
            raise ValueError("nt must be odd for Simpson integration")
        self.T, self.nt = float(T), int(nt)
        self.t = np.linspace(0.0, self.T, self.nt)
        self.dt = self.t[1] - self.t[0]
        w = np.ones(self.nt)
        w[1:-1:2], w[2:-1:2] = 4, 2
        self.w = w * self.dt / 3

    def integrate(self, f: np.ndarray) -> float:
        return float(self.w @ f)


def propagate(A: sp.spmatrix, v: np.ndarray, grid: TimeGrid) -> np.ndarray:
    """``e^{t_i A} v`` on the grid, shape (nt, dim)."""
    return expm_multiply(A, v, start=0, stop=grid.T, num=grid.nt, endpoint=True)


def costate(A: sp.spmatrix, w: np.ndarray, grid: TimeGrid) -> np.ndarray:
    """``lambda(t_i) = e^{(T - t_i) A^T} w``, shape (nt, dim)."""
    return propagate(A.T.tocsr(), w, grid)[::-1]


class FeatureDynamics:
    """Amplitudes, costate and generator-resolved transfers of one harmonic coefficient."""

    def __init__(self, families: dict, a0: np.ndarray, w: np.ndarray, T: float, nt: int = 201):
        self.families = {k: sp.csr_matrix(v) for k, v in families.items()}
        self.A = sum(self.families.values()).tocsr()
        self.a0, self.w = np.asarray(a0, float), np.asarray(w, float)
        self.grid = TimeGrid(T, nt)
        self.a = propagate(self.A, self.a0, self.grid)
        self.lam = costate(self.A, self.w, self.grid)
        self.c = float(self.w @ self.a[-1])

    @property
    def pi(self) -> np.ndarray:
        """Operator contributions pi_P(t_i), shape (nt, dim)."""
        return self.a * self.lam

    def transfer(self, j: str, i: int) -> sp.csr_matrix:
        """Directed transfers F^{(j)}_{Q->P}(t_i) as a sparse matrix indexed [P, Q]."""
        return sp.diags(self.lam[i]) @ self.families[j] @ sp.diags(self.a[i])

    def current(self, j: str, i: int) -> sp.csr_matrix:
        F = self.transfer(j, i)
        return (F - F.T).tocsr()

    def sensitivity(self, j: str) -> float:
        r"""theta_j dc/dtheta_j = sum_{P,Q} int F^{(j)}_{Q->P} dt for a family linear in its coupling (App. A D)."""
        return self.grid.integrate(np.einsum("tp,tp->t", self.lam, (self.families[j] @ self.a.T).T))

    def check_identities(self) -> dict:
        """Residuals of the exact identities listed in Appendix D (conservation, antisymmetry, continuity)."""
        idx = [0, self.grid.nt // 2, self.grid.nt - 1]
        conservation = float(np.max(np.abs(np.einsum("tp,tp->t", self.lam, self.a) - self.c)))
        anti, cont = 0.0, 0.0
        for i in idx:
            Jtot = sum(self.current(j, i) for j in self.families)
            anti = max(anti, float(abs(Jtot + Jtot.T).max()) if Jtot.nnz else 0.0)
            # continuity: d pi_P/dt = lambda_P (A a)_P - a_P (A^T lambda)_P  =  sum_Q J_{Q->P}
            dpi = self.lam[i] * (self.A @ self.a[i]) - self.a[i] * (self.A.T @ self.lam[i])
            cont = max(cont, float(np.max(np.abs(np.asarray(Jtot.sum(1)).ravel() - dpi))))
        # finite-difference check of the continuity equation at the grid midpoint
        k = self.grid.nt // 2
        fd = (self.pi[k + 1] - self.pi[k - 1]) / (2 * self.grid.dt)
        dpi = self.lam[k] * (self.A @ self.a[k]) - self.a[k] * (self.A.T @ self.lam[k])
        return dict(conservation=conservation, current_antisymmetry=anti, continuity=cont,
                    continuity_finite_difference=float(np.max(np.abs(fd - dpi))), c=self.c)
