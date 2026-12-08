"""Dataset II (quadratic feature Y_{2,-1}): spectrum, classification, the ZZ/YY pathway families, the exact ratio
C_ZZ : C_YY = -h_zz : h_yy, the common factor K and the role of dissipation (Sec. III B, Appendix D).
Writes results/dataset_II.json.

Usage:  python reproduce/dataset_II.py [--fine]
``--fine`` additionally runs the pathway search down to a cutoff of 0.01% of |c| (Appendix D F).
"""
import sys

import numpy as np
from scipy.sparse.linalg import expm_multiply

from common import Timer, classification, datasets, model, node_tex, save
from oppaths import pathways as pw
from oppaths.analysis import best_bias, harmonic_response, scores, taylor_coefficient
from oppaths.costate import TimeGrid, costate, propagate
from oppaths.models import hamiltonian_generator, pauli_qobj
from oppaths.pauli import restricted

log = Timer()
m = model("II")
B = m.basis
T, a0, w = m.T, m.a0, m.w()
R = w != 0
X0 = B.index("X0")
hzz, hyy = m.couplings["ZZ"], m.couplings["YY"]
out = dict(model=m.to_dict())

# ---------------------------------------------------------------- spectrum and classification
spec = m.spectrum()
c = spec[(2, -1)]
out["spectrum"] = {f"{l},{mm}": v for (l, mm), v in spec.items()}
out["c21"] = c
out["c00_Y00"] = spec[(0, 0)] / np.sqrt(4 * np.pi)
out["max_other_input_dependent"] = max(abs(v) for k, v in spec.items() if k not in ((2, -1), (0, 0)))
data = datasets("II")
(nc, yc), (nt, yt) = data
out["classification"] = classification(m, data)
Ys = lambda keep, n: harmonic_response(spec, keep, n)
out["harmonic_truncation"] = {
    "Y21 only, original bias": scores(Ys([(2, -1)], nt) + m.bias, yt),
    "Y00+Y21, original bias": scores(Ys([(0, 0), (2, -1)], nt) + m.bias, yt),
    "Y21 only, zero offset": scores(Ys([(2, -1)], nt), yt)}
out["qutip_check"] = dict(max_abs_diff=float(np.max(np.abs(m.simulate(nt[:5]) - m.output(nt[:5], 0.0)))))
log("spectrum and classification")

# ---------------------------------------------------------------- short-time expansion (first order)
w2 = float(m.projector.class_weights((2, -1))[B.class_from_label("yz")])
out["short_time"] = dict(w2=w2, first_order_numeric=taylor_coefficient(m.A, a0, w, 1),
                         first_order_analytic=2 * w2 * (hyy - hzz), zeroth_order=taylor_coefficient(m.A, a0, w, 0),
                         relative_ZZ=-hzz / (hyy - hzz), relative_YY=hyy / (hyy - hzz))


# ---------------------------------------------------------------- single-transition pathways out of X0
def direct_pathways(families, T_=T, nt=401):
    """Exact single-transition pathways X0 -> P (P in R) per generator: a_X0(0) A^(j)_{P X0} int lambda_P g dt."""
    grid = TimeGrid(T_, nt)
    A = sum(families.values()).tocsr()
    lam = costate(A, w, grid)
    e = np.zeros(B.dim); e[X0] = 1.0
    g = propagate(restricted(A, ~R), e, grid)[:, X0]
    out_ = {}
    for j, Aj in families.items():
        col = Aj.getcol(X0).tocoo()
        for P, v in zip(col.row, col.data):
            if R[P]:
                out_[(int(P), j)] = a0[X0] * v * grid.integrate(lam[:, P] * g)
    c_ = float(w @ expm_multiply(T_ * A, a0))
    return out_, c_, dict(g=g, lam=lam, grid=grid, A=A)


def families_eta(eta, couplings=None):
    mm = m.modified(eta=eta, couplings=couplings)
    return mm.generator_families


d, c1, aux = direct_pathways(m.generator_families)
fam_sum = lambda dd, j: sum(v for (P, jj), v in dd.items() if jj == j)
CZZ, CYY, CD = fam_sum(d, "ZZ"), fam_sum(d, "YY"), fam_sum(d, "D")
out["pathways"] = dict(
    C_ZZ=CZZ / c, C_YY=CYY / c, C_ZZ_plus_YY=(CZZ + CYY) / c, remainder=1 - (CZZ + CYY) / c, ratio=CZZ / CYY,
    ratio_predicted=-hzz / hyy, D_direct=CD / c,
    pieces=[dict(label=B.label(P), tex=node_tex(B, P), generator=j, value=v / c)
            for (P, j), v in sorted(d.items(), key=lambda kv: -abs(kv[1]))],
    single_transition_total=sum(d.values()) / c)
# pure-decay variant of the return propagator
gamma = -float(aux["A"][X0, X0])
d_exp = {k: v * 0 for k, v in d.items()}
for (P, j) in d:
    v = m.generator_families[j][P, X0]
    d_exp[(P, j)] = a0[X0] * v * aux["grid"].integrate(aux["lam"][:, P] * np.exp(-gamma * aux["grid"].t))
out["pathways"]["single_transition_pure_decay"] = sum(d_exp.values()) / c
out["gamma_X0"] = gamma
out["gamma_formula"] = 2 * sum(m.jumps[0][k] ** 2 for k in ("Z1", "X0Y1", "X0Z1", "Y0X1", "Z0X1"))
out["g_vs_exp_maxdiff"] = float(np.max(np.abs(aux["g"] - np.exp(-gamma * aux["grid"].t))))

fe = pw.first_entry(m.generator_families, a0, w, T, nt=401)
out["first_entry"] = dict(total=fe.total / c, by_generator=fe.by_generator(),
                          from_X0=fe.by(lambda g, P, Q: "X0" if Q == X0 else "other")["X0"],
                          from_X0_by_generator=fe.by(lambda g, P, Q: g if Q == X0 else "other sources"))
res = pw.operator_pathways(m.generator_families, a0, w, T, tau=0.01, nt=401)
mir = pw.combine_mirror(pw.resolve_generators(res, m.generator_families), B)
out["pathway_search"] = dict(search=res.summary(), tau=0.01,
                             top=[dict(nodes=[node_tex(B, i) for i in p["seq"]], gens=p["gens"], value=p["value"])
                                  for p in mir[:10]])
log("pathways")

# ---------------------------------------------------------------- common factor K and dissipation
def K_of(eta):
    dd, cc, ax = direct_pathways(families_eta(eta))
    iy1, iy2 = B.index("Y0Z1"), B.index("Y0Z-1")
    Lam = ax["lam"][:, iy1] + ax["lam"][:, iy2]
    return dict(K=a0[X0] * ax["grid"].integrate(ax["g"] * Lam), g=ax["g"], Lam=Lam, c=cc,
                CZZ=fam_sum(dd, "ZZ"), CYY=fam_sum(dd, "YY"), grid=ax["grid"])

K0, K1 = K_of(0.0), K_of(1.0)
gr = K1["grid"]
out["K"] = dict(K=K1["K"], check_CZZ_plus_CYY=(2 * (hyy - hzz) * K1["K"]) / (K1["CZZ"] + K1["CYY"]),
                ratio_total=K1["K"] / K0["K"],
                ratio_return_propagator_only=a0[X0] * gr.integrate(K1["g"] * K0["Lam"]) / K0["K"],
                ratio_costates_only=a0[X0] * gr.integrate(K0["g"] * K1["Lam"]) / K0["K"],
                g0_is_one=float(np.max(np.abs(K0["g"] - 1))))
eta_scan = []
for eta in (0.0, 0.5, 1.0, 2.0):
    mm = m.modified(eta=eta)
    dd, cc, _ = direct_pathways(mm.generator_families)
    eta_scan.append(dict(eta=eta, c21=cc, coherent_families=(fam_sum(dd, "ZZ") + fam_sum(dd, "YY")) / cc,
                         ratio=fam_sum(dd, "ZZ") / fam_sum(dd, "YY"), **classification(mm, data)))
out["eta_scan"] = eta_scan
log("K and eta scan")

# ---------------------------------------------------------------- ratio robustness and translation-breaking control
rows = []
rng = np.random.default_rng(3)
cases = [("trained, T", dict(T_=t), {}, 1.0) for t in (0.1, 0.5, 2.0, 4.0)]
cases += [("trained, eta", {}, {}, e) for e in (0.0, 0.5, 2.0)]
for k in range(3):
    cases.append((f"random couplings {k}", dict(T_=float(rng.uniform(0.5, 3))),
                  dict(X=rng.uniform(-1, 1), XX=rng.uniform(-1.5, 1.5), YY=rng.uniform(-1.5, 1.5),
                       ZZ=rng.uniform(-1.5, 1.5)), 1.0))
for tag, kw, cpl, eta in cases:
    mm = m.modified(eta=eta, couplings=cpl or None)
    dd, cc, _ = direct_pathways(mm.generator_families, **kw)
    r = fam_sum(dd, "ZZ") / fam_sum(dd, "YY")
    pred = -mm.couplings["ZZ"] / mm.couplings["YY"]
    rows.append(dict(case=tag, T=kw.get("T_", T), eta=eta, ratio=r, predicted=pred, rel_dev=abs(r / pred - 1)))
fam_ctrl = dict(m.generator_families)
fam_ctrl["ZZ on bond (2,3)"] = hamiltonian_generator(0.8 * pauli_qobj("Z2Z3", m.N), B)   # breaks translation invariance
dd, cc, _ = direct_pathways(fam_ctrl)
r = fam_sum(dd, "ZZ") / fam_sum(dd, "YY")
out["ratio_robustness"] = dict(cases=rows, max_rel_dev=max(x["rel_dev"] for x in rows),
                               translation_breaking_control=dict(ratio=r, predicted=-hzz / hyy,
                                                                 rel_dev=abs(r / (-hzz / hyy) - 1)))
log("ratio robustness")

# ---------------------------------------------------------------- absolute remainder at the trained point
res3 = pw.operator_pathways(m.generator_families, a0, w, T, tau=1e-3, nt=201)
gp = pw.resolve_generators(res3, m.generator_families)
dom = [p for p in gp if len(p["seq"]) == 2 and p["seq"][0] == X0 and p["gens"] in (["ZZ"], ["YY"])]
rest_abs = (sum(abs(p["value"]) for p in gp if p not in dom)
            + (sum(map(abs, res3.pruned)) + sum(map(abs, res3.unexpanded))) / abs(res3.c))
out["remainder_abs_lower_bound"] = dict(tau=1e-3, value=rest_abs, search=res3.summary())
if "--fine" in sys.argv:
    res4 = pw.operator_pathways(m.generator_families, a0, w, T, tau=1e-4, nt=201, max_nodes=100000)
    gp4 = pw.resolve_generators(res4, m.generator_families)
    mir4 = pw.combine_mirror(gp4, B)
    branch_groups = {}
    for seq, v in zip(res4.pruned_seqs, res4.pruned):            # pruned branches combined with their mirror images
        key = max(tuple(seq), tuple(B.mirror(i) for i in seq))
        branch_groups[key] = branch_groups.get(key, 0.0) + v
    dom4 = [p for p in gp4 if len(p["seq"]) == 2 and p["seq"][0] == X0 and p["gens"] in (["ZZ"], ["YY"])]
    out["fine_search"] = dict(
        tau=1e-4, n_complete=len(res4.complete), search=res4.summary(),
        abs_omitted_mirror_combined=sum(abs(p["value"]) for p in mir4 if not (len(p["seq"]) == 2 and p["gens"] in (["ZZ"], ["YY"])))
        + (sum(map(abs, branch_groups.values())) + sum(map(abs, res4.unexpanded))) / abs(res4.c),
        abs_omitted=(sum(map(abs, res4.pruned)) + sum(map(abs, res4.unexpanded))) / abs(res4.c),
        remainder_abs_lower_bound=sum(abs(p["value"]) for p in gp4 if p not in dom4)
        + (sum(map(abs, res4.pruned)) + sum(map(abs, res4.unexpanded))) / abs(res4.c))
log("remainder")

# ---------------------------------------------------------------- generator interventions
def intervention(mm):
    (nc_, yc_), (nt_, yt_) = data
    fc, ft = mm.output(nc_, 0.0), mm.output(nt_, 0.0)
    _, br, _ = best_bias(-fc, yc_)
    return dict(c21=mm.spectrum()[(2, -1)], **classification(mm, data),
                sign_reversed_recalibrated=scores(-ft + br, yt_))

avg = 0.5 * (hyy + hzz)
out["interventions"] = {"remove YY": intervention(m.modified(couplings={"YY": 0.0})),
                        "remove XX": intervention(m.modified(couplings={"XX": 0.0})),
                        "remove ZZ": intervention(m.modified(couplings={"ZZ": 0.0})),
                        "h_yy = h_zz": intervention(m.modified(couplings={"YY": avg, "ZZ": avg}))}
log("interventions")
save("dataset_II", out, optional=("fine_search",))
