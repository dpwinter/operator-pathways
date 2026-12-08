r"""Translation-invariant spin-ring classifiers built with QuTiP (Sec. III and Appendix D of the paper).

A model is specified by Hamiltonian families (one coefficient times a local term translated over all sites or bonds),
translation-invariant jump operators, an evolution time T, a readout observable M and a classical bias b:

    d rho/dt = -i[H, rho] + sum_i ( J_i rho J_i^dag - {J_i^dag J_i, rho}/2 ),     f(n) = Tr[M rho_n(T)] + b.

Each Hamiltonian family is one generator label of the pathway analysis (e.g. ``ZZ`` for sum_i h_zz Z_i Z_{i+1}); all
jump operators together form the single dissipative label ``D`` (cross terms within a jump operator retained).
The JSON model files in ``models/`` use exactly this structure.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache

import numpy as np
import qutip as qt
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from .features import HarmonicProjector, response
from .pauli import PauliBasis


@lru_cache(maxsize=None)
def basis_for(N: int) -> PauliBasis:
    return PauliBasis(N)


@lru_cache(maxsize=None)
def projector_for(N: int) -> HarmonicProjector:
    return HarmonicProjector(basis_for(N))


_Q = {"I": qt.qeye(2), "X": qt.sigmax(), "Y": qt.sigmay(), "Z": qt.sigmaz()}


def pauli_qobj(label: str, N: int, shift: int = 0) -> qt.Qobj:
    """Pauli string such as ``'X0Z1'`` (sites relative, taken modulo N) translated by ``shift`` sites."""
    ops = ["I"] * N
    for l, s in re.findall(r"([XYZ])(-?\d+)", label):
        ops[(int(s) + shift) % N] = l
    return qt.tensor([_Q[o] for o in ops])


def local_operator(terms: dict, N: int, shift: int = 0) -> qt.Qobj:
    """``sum_label c_label P_label`` translated by ``shift``; complex coefficients may be given as ``[re, im]``."""
    out = 0
    for lab, c in terms.items():
        c = complex(*c) if isinstance(c, (list, tuple)) else c
        if c != 0:
            out = out + c * pauli_qobj(lab, N, shift)
    return out if isinstance(out, qt.Qobj) else 0 * pauli_qobj("", N)


def translated_sum(terms: dict, N: int) -> qt.Qobj:
    return sum(local_operator(terms, N, s) for s in range(N))


def hamiltonian_generator(H: qt.Qobj, basis: PauliBasis) -> sp.csr_matrix:
    """Pauli-space generator of the coherent part, A_PQ = 2^{-N} Tr[P i[H, Q]]."""
    return basis.heisenberg_generator(qt.liouvillian(H))


def dissipator_generator(jumps, basis: PauliBasis) -> sp.csr_matrix:
    """Pauli-space generator of sum_k D[J_k] (each J_k a complete, possibly multi-component jump operator)."""
    L = sum(qt.lindblad_dissipator(J) for J in jumps)
    return basis.heisenberg_generator(L)


@dataclass
class SpinRingModel:
    """Fixed trained classifier on an N-site periodic ring."""

    name: str
    N: int
    T: float
    readout: dict                     # {Pauli label: coefficient}, e.g. {"X0": 0.5}
    hamiltonian: dict                 # {family label: {"coef": h, "term": {Pauli label: c}}}
    jumps: list = field(default_factory=list)   # list of {Pauli label: c or [re, im]}, each translated over all sites
    bias: float = 0.0
    target: tuple = (0, 0)
    eta: float = 1.0                  # dissipation strength multiplier, L = L_H + eta L_D
    dissipator_label: str = "D"
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_json(cls, path) -> "SpinRingModel":
        d = json.load(open(path))
        d["target"] = tuple(d.get("target", (0, 0)))
        return cls(**d)

    def to_dict(self) -> dict:
        return dict(name=self.name, N=self.N, T=self.T, readout=self.readout, hamiltonian=self.hamiltonian,
                    jumps=self.jumps, bias=self.bias, target=list(self.target), eta=self.eta,
                    dissipator_label=self.dissipator_label, meta=self.meta)

    def modified(self, couplings: dict | None = None, jumps: list | None = None, eta: float | None = None,
                 T: float | None = None) -> "SpinRingModel":
        """Copy with changed Hamiltonian coefficients (``{label: h}``), jump operators, eta or T (interventions)."""
        ham = {k: dict(v) for k, v in self.hamiltonian.items()}
        for k, h in (couplings or {}).items():
            ham[k]["coef"] = h
        return replace(self, hamiltonian=ham, jumps=self.jumps if jumps is None else jumps,
                       eta=self.eta if eta is None else eta, T=self.T if T is None else T)

    @property
    def basis(self) -> PauliBasis:
        return basis_for(self.N)

    @property
    def projector(self) -> HarmonicProjector:
        return projector_for(self.N)

    @property
    def couplings(self) -> dict:
        return {k: v["coef"] for k, v in self.hamiltonian.items()}

    # ------------------------------------------------------------------ QuTiP objects
    def hamiltonian_families(self) -> dict:
        return {k: v["coef"] * translated_sum(v["term"], self.N) for k, v in self.hamiltonian.items()}

    def H(self) -> qt.Qobj:
        return sum(self.hamiltonian_families().values())

    def jump_operators(self) -> list:
        out = []
        for terms in self.jumps:
            for s in range(self.N):
                J = local_operator(terms, self.N, s)
                if J.norm() > 0:
                    out.append(np.sqrt(self.eta) * J)
        return out

    def M(self) -> qt.Qobj:
        return local_operator(self.readout, self.N)

    # ------------------------------------------------------------------ Pauli-space generator
    @cached_property
    def generator_families(self) -> dict:
        """``{label: A^(j)}`` with Hamiltonian family labels and the complete dissipator ``D``."""
        out = {k: hamiltonian_generator(H, self.basis) for k, H in self.hamiltonian_families().items()
               if self.hamiltonian[k]["coef"] != 0}
        J = self.jump_operators()
        if J:
            out[self.dissipator_label] = dissipator_generator(J, self.basis)
        return out

    @cached_property
    def A(self) -> sp.csr_matrix:
        return sum(self.generator_families.values()).tocsr()

    @cached_property
    def a0(self) -> np.ndarray:
        return self.basis.vector(self.readout)

    def amplitudes(self, t: float | None = None) -> np.ndarray:
        """Pauli coefficients of the Heisenberg observable O(t) = e^{t L^dag}(M); default t = T."""
        return expm_multiply((self.T if t is None else t) * self.A, self.a0)

    @cached_property
    def aT(self) -> np.ndarray:
        return self.amplitudes()

    def w(self, lm=None, classes=None) -> np.ndarray:
        return self.projector.w(self.target if lm is None else lm, classes)

    @property
    def target_set(self) -> np.ndarray:
        return self.w() != 0

    def spectrum(self) -> dict:
        return self.projector.spectrum(self.aT)

    def coefficient(self, lm=None) -> float:
        return float(self.w(lm) @ self.aT)

    # ------------------------------------------------------------------ classifier
    def output(self, n: np.ndarray, bias: float | None = None) -> np.ndarray:
        """Continuous output f(n) = Tr[O(T) rho(n)] + b from the Pauli expansion."""
        return response(self.basis, self.aT, n) + (self.bias if bias is None else bias)

    def simulate(self, n: np.ndarray, nsteps: int = 2) -> np.ndarray:
        """Reference Schroedinger-picture simulation with ``qutip.mesolve`` (no bias): Tr[M rho_n(T)]."""
        n = np.atleast_2d(n)
        H, c_ops, M = self.H(), self.jump_operators(), self.M()
        out = []
        for v in n:
            rho1 = 0.5 * (qt.qeye(2) + v[0] * qt.sigmax() + v[1] * qt.sigmay() + v[2] * qt.sigmaz())
            rho = qt.tensor([rho1] * self.N)
            res = qt.mesolve(H, rho, np.linspace(0, self.T, nsteps), c_ops, e_ops=[M],
                             options=dict(atol=1e-12, rtol=1e-10, nsteps=100000))
            out.append(float(np.real(res.expect[0][-1])))
        return np.array(out)


def load_model(name: str, models_dir=None) -> SpinRingModel:
    """Load ``models/dataset_<name>.json`` (name in I, II, III) from the repository."""
    from pathlib import Path
    if models_dir is None:
        candidates = [Path(__file__).resolve().parents[2] / "models", Path.cwd() / "models", Path.cwd().parent / "models"]
        models_dir = next((d for d in candidates if (d / f"dataset_{name}.json").exists()), candidates[0])
    return SpinRingModel.from_json(Path(models_dir) / f"dataset_{name}.json")
