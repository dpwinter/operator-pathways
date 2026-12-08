r"""Pauli strings on a periodic ring of N qubits and the Heisenberg generator in the Pauli basis.

Pauli strings are indexed by integers ``i = sum_k mu_k 4**(N-1-k)`` with ``mu_k in {0,1,2,3} = {I,X,Y,Z}`` on
site ``k`` (site 0 is the leftmost tensor factor, as in ``qutip.tensor``). Sites are printed relative to the
readout site 0, i.e. site ``k > N//2`` is printed as ``k - N``.

The Pauli-space generator is defined as in Eq. (A3) of the paper,

    A_PQ = 2^{-N} Tr[ P  L^dagger(Q) ],

where ``L^dagger`` is the adjoint (Heisenberg) Lindbladian. It is obtained from a QuTiP superoperator
``L`` (Schroedinger picture, column-stacking convention) as ``A = U^H L^H U / 2^N`` with ``U[:, P] = vec(P)``.
"""
from __future__ import annotations

import itertools
import re
from functools import cached_property

import numpy as np
import scipy.sparse as sp

LETTERS = "IXYZ"
_SIG = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)


class PauliBasis:
    """Complete Pauli basis {I, X, Y, Z}^{(x) N} of an N-site ring."""

    def __init__(self, N: int):
        self.N = int(N)
        self.dim = 4 ** self.N
        self.hilbert_dim = 2 ** self.N
        self.idx = np.array(list(itertools.product(range(4), repeat=self.N)), dtype=np.int8)
        # numbers of X, Y, Z factors -> encoding class (input monomial n_x^p n_y^q n_z^r)
        self.counts = np.stack([(self.idx == mu).sum(1) for mu in (1, 2, 3)], 1)
        self.weight = (self.idx != 0).sum(1)

    # ------------------------------------------------------------------ indexing and labels
    def index(self, spec) -> int:
        """Index of a Pauli string given as ``{site: letter}`` or as a label such as ``'X0Z-1'``."""
        if isinstance(spec, str):
            spec = {int(s): l for l, s in re.findall(r"([XYZ])(-?\d+)", spec)}
        mu = [0] * self.N
        for s, l in spec.items():
            mu[int(s) % self.N] = LETTERS.index(l)
        return int(sum(m * 4 ** (self.N - 1 - k) for k, m in enumerate(mu)))

    def site(self, k: int) -> int:
        return k if k <= self.N // 2 else k - self.N

    def label(self, i: int) -> str:
        """Label with sites relative to the readout site, e.g. ``'Y0Z1'`` or ``'Z-1Y0Z1'``."""
        toks = sorted(((self.site(k), LETTERS[mu]) for k, mu in enumerate(self.idx[i]) if mu))
        return "".join(f"{l}{s}" for s, l in toks) or "I"

    def tex(self, i: int, pm: bool = False) -> str:
        """LaTeX label; with ``pm=True`` the reflection pair ``P``/``mirror(P)`` is written with ``\\pm``."""
        toks = sorted(((self.site(k), LETTERS[mu]) for k, mu in enumerate(self.idx[i]) if mu))
        out = ""
        for s, l in toks:
            if pm and s != 0 and self.mirror(i) != i:
                sgn = "\\pm" if s > 0 else "\\mp"
                out += f"{l}_{{{sgn}{abs(s)}}}"
            else:
                out += f"{l}_{{{s}}}"
        return out or "I"

    def mirror(self, i: int) -> int:
        """Reflection about the readout site, k -> -k."""
        mu = self.idx[i].astype(int)
        return int(sum(mu[(-k) % self.N] * 4 ** (self.N - 1 - k) for k in range(self.N)))

    def translate(self, i: int, shift: int) -> int:
        mu = self.idx[i].astype(int)
        return int(sum(mu[(k - shift) % self.N] * 4 ** (self.N - 1 - k) for k in range(self.N)))

    @cached_property
    def mirror_perm(self) -> np.ndarray:
        return np.array([self.mirror(i) for i in range(self.dim)])

    def pattern(self, i: int) -> str:
        """Translation- and reflection-invariant lattice pattern of a Pauli string, e.g. ``'YZ'`` for Y0Z1."""
        toks = [(k, LETTERS[mu]) for k, mu in enumerate(self.idx[i]) if mu]
        best = None
        for r in (1, -1):
            for sh in range(self.N):
                pos = [((r * k + sh) % self.N, l) for k, l in toks]
                lo = min(p for p, _ in pos)
                d = {p - lo: l for p, l in pos}
                span = max(d)
                pat = "".join(d.get(k, "I") for k in range(span + 1))
                if best is None or (span, pat) < best:
                    best = (span, pat)
        return best[1] if best else "I"

    @staticmethod
    def pattern_tex(pat: str) -> str:
        """``'YIZ'`` -> ``Y_0Z_{\\pm2}`` (anchored at the first site; symmetric patterns use explicit sites)."""
        sym = pat == pat[::-1]
        out = ""
        for k, l in enumerate(pat):
            if l == "I":
                continue
            out += f"{l}_{{{k}}}" if (k == 0 or sym) else f"{l}_{{\\pm{k}}}"
        return out

    # ------------------------------------------------------------------ encoding classes
    @cached_property
    def class_id(self) -> np.ndarray:
        """Flat encoding-class index ``p (N+1)^2 + q (N+1) + r`` of every Pauli string."""
        n1 = self.N + 1
        return self.counts[:, 0] * n1 ** 2 + self.counts[:, 1] * n1 + self.counts[:, 2]

    def class_pqr(self, cid: int):
        n1 = self.N + 1
        return cid // n1 ** 2, (cid // n1) % n1, cid % n1

    def class_label(self, cid: int) -> str:
        """Monomial label of an encoding class, e.g. ``'x^2y'`` (``'1'`` for the identity)."""
        p, q, r = self.class_pqr(int(cid))
        s = "".join(f"{v}{'^' + str(e) if e > 1 else ''}" for v, e in (("x", p), ("y", q), ("z", r)) if e)
        return s or "1"

    def class_from_label(self, lab: str) -> int:
        e = dict(x=0, y=0, z=0)
        for v, ex in re.findall(r"([xyz])(?:\^(\d+))?", lab):
            e[v] = int(ex) if ex else 1
        n1 = self.N + 1
        return e["x"] * n1 ** 2 + e["y"] * n1 + e["z"]

    def class_sums(self, a: np.ndarray) -> np.ndarray:
        """Sum of Pauli coefficients per encoding class, shaped (N+1, N+1, N+1) and indexed [p, q, r]."""
        n1 = self.N + 1
        return np.bincount(self.class_id, weights=np.real(a), minlength=n1 ** 3).reshape(n1, n1, n1)

    # ------------------------------------------------------------------ operators
    def matrix(self, i: int) -> sp.csr_matrix:
        m = None
        for mu in self.idx[i]:
            a = sp.csr_matrix(_SIG[mu])
            m = a if m is None else sp.kron(m, a, format="csr")
        return m

    @cached_property
    def vec_matrix(self) -> sp.csc_matrix:
        """``U`` with ``U[:, P] = vec(P)`` (column stacking, as in QuTiP)."""
        D, N = self.hilbert_dim, self.N
        bits = np.array([[(c >> (N - 1 - k)) & 1 for k in range(N)] for c in range(D)])        # (D, N)
        xb = np.isin(self.idx, (1, 2)).astype(int)                                              # (4^N, N)
        rows_bits = bits[None, :, :] ^ xb[:, None, :]                                            # r = c xor x
        r = (rows_bits * (1 << np.arange(N - 1, -1, -1))).sum(-1)                               # (4^N, D)
        c = np.broadcast_to(np.arange(D), r.shape)
        val = np.ones(r.shape, dtype=complex)
        for k in range(N):
            mu = self.idx[:, k][:, None]
            rb, cb = rows_bits[:, :, k], bits[None, :, k]
            val *= np.where(mu == 0, 1, np.where(mu == 1, 1, np.where(mu == 3, 1 - 2 * cb, np.where(rb == 0, -1j, 1j))))
        P = np.broadcast_to(np.arange(self.dim)[:, None], r.shape)
        return sp.csc_matrix((val.ravel(), ((r + c * D).ravel(), P.ravel())), shape=(D * D, self.dim))

    def coefficients(self, O: np.ndarray) -> np.ndarray:
        """Pauli coefficients ``a_P = 2^{-N} Tr[P O]`` of a dense operator (complex for non-Hermitian O)."""
        v = np.asarray(O).ravel(order="F")
        return np.asarray(self.vec_matrix.conj().T @ v).ravel() / self.hilbert_dim

    def operator(self, a: np.ndarray) -> np.ndarray:
        """Dense operator ``sum_P a_P P``."""
        D = self.hilbert_dim
        return np.asarray(self.vec_matrix @ np.asarray(a, dtype=complex)).reshape(D, D, order="F")

    def vector(self, terms: dict) -> np.ndarray:
        """Coefficient vector from ``{label: coefficient}``."""
        a = np.zeros(self.dim)
        for lab, v in terms.items():
            a[self.index(lab)] += v
        return a

    # ------------------------------------------------------------------ superoperators -> Pauli generators
    def heisenberg_generator(self, superop, tol: float = 1e-12) -> sp.csr_matrix:
        r"""Pauli-space Heisenberg generator ``A_PQ = 2^{-N} Tr[P L^\dagger(Q)]`` of a Schroedinger-picture
        superoperator (a ``qutip.Qobj`` of type ``super`` or a scipy sparse matrix in column-stacking convention)."""
        L = superop.data.as_scipy() if hasattr(superop, "data") else superop
        U = self.vec_matrix
        A = (U.conj().T @ (L.conj().T @ U)) / self.hilbert_dim
        A = sp.csr_matrix(A)
        if A.nnz and abs(A.imag).max() > 1e-9:
            raise ValueError("generator has imaginary Pauli-space elements; superoperator is not Hermiticity preserving")
        A = sp.csr_matrix(A.real)
        A.data[np.abs(A.data) < tol] = 0.0
        A.eliminate_zeros()
        return A


def restricted(A: sp.spmatrix, mask: np.ndarray) -> sp.csr_matrix:
    """Restricted generator ``Pi_S A Pi_S`` for a boolean mask of the subset S."""
    D = sp.diags(mask.astype(float))
    return (D @ A @ D).tocsr()
