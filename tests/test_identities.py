"""Exact identities of the framework (Appendices A, B and D of the paper)."""
import numpy as np
import pytest
import qutip as qt

from oppaths import pathways as pw
from oppaths.costate import FeatureDynamics
from oppaths.features import HarmonicProjector, bloch, real_sph_harm
from oppaths.models import dissipator_generator, hamiltonian_generator, local_operator, translated_sum
from oppaths.pauli import PauliBasis


@pytest.fixture(scope="module")
def small():
    """Random translation-invariant Lindblad model on N = 3 sites."""
    N = 3
    B = PauliBasis(N)
    H = 0.7 * translated_sum({"Z0Z1": 1}, N) + 0.4 * translated_sum({"X0": 1}, N) - 0.3 * translated_sum({"X0Y1": 1}, N)
    J = [local_operator({"X0": 0.3, "Y0": [0.2, -0.4], "Z0Z1": 0.25}, N, s) for s in range(N)]
    return B, H, J


def test_pauli_roundtrip(small):
    B, _, _ = small
    rng = np.random.default_rng(1)
    a = rng.normal(size=B.dim)
    assert np.allclose(B.coefficients(B.operator(a)), a)
    assert B.label(B.index("X0Z-1Y1")) == "Z-1X0Y1"
    assert B.mirror(B.index("Y0Z1")) == B.index("Y0Z-1")


def test_generator_matches_direct_definition(small):
    """A_PQ = 2^{-N} Tr[P L^dag(Q)] with L^dag(O) = i[H, O] + sum_k (J^dag O J - {J^dag J, O}/2)."""
    B, H, J = small
    A = (hamiltonian_generator(H, B) + dissipator_generator(J, B)).toarray()
    Hm, Jm = H.full(), [j.full() for j in J]
    rng = np.random.default_rng(2)
    for Q in rng.choice(B.dim, 8, replace=False):
        O = B.matrix(Q).toarray()
        L = 1j * (Hm @ O - O @ Hm)
        for j in Jm:
            L += j.conj().T @ O @ j - 0.5 * (j.conj().T @ j @ O + O @ j.conj().T @ j)
        assert np.allclose(A[:, Q], np.real(B.coefficients(L)), atol=1e-12)


def test_heisenberg_matches_mesolve(small):
    B, H, J = small
    A = (hamiltonian_generator(H, B) + dissipator_generator(J, B)).tocsr()
    from scipy.sparse.linalg import expm_multiply
    a0 = B.vector({"X0": 0.5})
    aT = expm_multiply(0.8 * A, a0)
    n = bloch(1.1, 0.4)
    rho1 = 0.5 * (qt.qeye(2) + n[0] * qt.sigmax() + n[1] * qt.sigmay() + n[2] * qt.sigmaz())
    res = qt.mesolve(H, qt.tensor([rho1] * 3), [0, 0.8], J, e_ops=[0.5 * local_operator({"X0": 1}, 3)],
                     options=dict(atol=1e-12, rtol=1e-10))
    from oppaths.features import response
    assert abs(response(B, aT, n[None])[0] - res.expect[0][-1]) < 1e-8


def test_real_harmonics_convention():
    P = HarmonicProjector(PauliBasis(3))
    G = (P._Yq * P.weights) @ P._Yq.T
    assert np.allclose(G, np.eye(len(P.lms)), atol=1e-12)                        # orthonormal
    th, ph = 1.0, 0.3
    x, y, z = bloch(th, ph)
    assert np.isclose(real_sph_harm(1, 0, th, ph), np.sqrt(3 / (4 * np.pi)) * z)
    assert np.isclose(real_sph_harm(2, -1, th, ph), np.sqrt(15 / (4 * np.pi)) * y * z)
    assert np.isclose(real_sph_harm(3, -3, th, ph), np.sqrt(35 / (32 * np.pi)) * (3 * x ** 2 * y - y ** 3))


def test_costate_conservation_and_currents(model_II):
    m = model_II
    fd = FeatureDynamics(m.generator_families, m.a0, m.w(), m.T, nt=101)
    chk = fd.check_identities()
    assert chk["conservation"] < 1e-12
    assert chk["current_antisymmetry"] < 1e-12
    assert chk["continuity"] < 1e-12
    assert chk["continuity_finite_difference"] < 1e-3


def test_sensitivity_identity(model_II):
    """theta_j dc/dtheta_j = sum of directed transfers of family j (Appendix A D)."""
    m = model_II
    fd = FeatureDynamics(m.generator_families, m.a0, m.w(), m.T, nt=401)
    h, eps = m.couplings["ZZ"], 1e-5
    dc = (m.modified(couplings={"ZZ": h + eps}).coefficient() - m.modified(couplings={"ZZ": h - eps}).coefficient()) / (2 * eps)
    assert abs(fd.sensitivity("ZZ") - h * dc) < 1e-8


def test_first_entry_is_complete(model_I):
    m = model_I
    fe = pw.first_entry(m.generator_families, m.a0, m.w(), m.T, nt=401)
    assert abs(fe.total / fe.c - 1) < 1e-8


@pytest.mark.slow
def test_operator_pathways_close(model_II):
    m = model_II
    res = pw.operator_pathways(m.generator_families, m.a0, m.w(), m.T, tau=0.01, nt=201)
    assert abs(res.closure - 1) < 1e-6
    split = pw.resolve_generators(res, m.generator_families)
    assert abs(sum(p["value"] for p in split) - res.resolved) < 1e-12


def test_class_pathway_forward_equals_refinement(model_III):
    """Forward evaluation of a class pathway equals the sum of its operator-entry refinement (Appendix B E)."""
    m = model_III
    B = m.basis
    seq = [B.class_from_label(k) for k in ("y", "xz", "x^2y")]
    v = pw.class_pathway_value(m.generator_families, m.a0, m.w(), B.class_id, seq, ["ZZ", "YY"], m.T)
    pieces = pw.refine_class_pathway(m.generator_families, m.a0, m.w(), B.class_id, seq, ["ZZ", "YY"], m.T,
                                     group=lambda i: i, label=lambda r: B.label(r[0]), cut=0.0)
    c = m.coefficient()
    assert abs(sum(x for _, x in pieces) - v / c) < 1e-6


def test_training_gradient(model_III):
    """Costate gradient of the training loss against finite differences."""
    from oppaths.features import sample_dataset
    from oppaths.training import LinearGeneratorModel
    m = model_III
    U = {k: A / m.couplings[k] for k, A in m.generator_families.items()}
    lm = LinearGeneratorModel(m.basis, U, m.a0, m.T, nt=81)
    n, y = sample_dataset("III", 200, 5)
    p = np.array([m.couplings[k] for k in U] + [m.bias])
    _, g, _ = lm.loss_and_grad(p, n, y)
    for k in range(len(p)):
        e = np.zeros_like(p); e[k] = 1e-6
        fd = (lm.loss_and_grad(p + e, n, y)[0] - lm.loss_and_grad(p - e, n, y)[0]) / 2e-6
        assert abs(fd - g[k]) < 1e-5 * max(1, abs(fd))
