"""Dataset III (cubic feature Y_{3,-3}): spectrum, classification, short-time expansion, class-level pathways with
operator-entry refinement, sign-reversal diagnostics, joint first-entry x final-class decomposition, interventions,
exchange anisotropy and the product-state mean-field comparison (Sec. III C, Appendices B and D).
Writes results/dataset_III.json (about 8 minutes).

Usage:  python reproduce/dataset_III.py [--unrounded]
``--unrounded`` uses the couplings of reproduce/train_dataset_III.py before rounding to the three decimals printed in
the paper and writes results/dataset_III_unrounded.json.
"""
import json
import re
import sys
from dataclasses import replace

import numpy as np
from scipy.sparse.linalg import expm_multiply

from common import RESULTS, Timer, classification, datasets, model, save
from oppaths import pathways as pw
from oppaths.analysis import (best_bias, charge_sectors, meanfield_spectrum, meanfield_xyz, scores,
                              sign_change_time, taylor_coefficient)
from oppaths.costate import FeatureDynamics

log = Timer()
m = model("III")
NAME = "dataset_III"
if "--unrounded" in sys.argv:          # couplings and bias of the retrained model before rounding to three decimals
    t = json.load(open(RESULTS / "train_dataset_III.json"))["truncated"]
    m = replace(m.modified(couplings={"XX": t["h_xx"], "YY": t["h_yy"], "ZZ": t["h_zz"]}), bias=t["bias"])
    NAME = "dataset_III_unrounded"
B = m.basis
fam, a0, T = m.generator_families, m.a0, m.T
w = m.w()
R = w != 0
hxx, hyy, hzz = (m.couplings[k] for k in ("XX", "YY", "ZZ"))
cid = B.class_from_label
cl = B.class_label
out = dict(model=m.to_dict())

# ---------------------------------------------------------------- spectrum and classification
spec = m.spectrum()
c = spec[(3, -3)]
power = sum(v ** 2 for (l, mm), v in spec.items() if l > 0)
out["spectrum"] = {f"{l},{mm}": v for (l, mm), v in spec.items()}
out["c33"], out["target_power_fraction"] = c, c ** 2 / power
out["target_classes"] = sorted(cl(k) for k in np.unique(B.class_id[R]))
data = datasets("III")
(nc, yc), (nt, yt) = data
out["classification"] = classification(m, data)
out["qutip_check"] = dict(max_abs_diff=float(np.max(np.abs(m.simulate(nt[:5]) - m.output(nt[:5], 0.0)))))
out["identities"] = FeatureDynamics(fam, a0, w, T, nt=201).check_identities()
log("spectrum and classification")

# ---------------------------------------------------------------- short-time expansion and sign change
w3 = float(m.projector.class_weights((3, -3))[cid("x^2y")])
orders = [taylor_coefficient(m.A, a0, w, k) for k in range(8)]
out["short_time"] = dict(w3=w3, w3_exact=float(np.sqrt(2 * np.pi / 35)), taylor=orders,
                         second_order_coefficient=orders[2],
                         second_order_analytic=2 * w3 * (hxx - hyy) * (hzz - hxx),
                         second_order_at_T=orders[2] * T ** 2,
                         sign_change_time=sign_change_time(m.A, a0, w, 1.0, 1.8))
log("short-time")

# ---------------------------------------------------------------- class-level pathways (Fig. 5b)
res = pw.class_pathways(fam, a0, w, B.class_id, T, tau=0.005, nt=201)
comp = sorted(res.complete, key=lambda p: -abs(p["value"]))
plist = [dict(classes=[cl(k) for k in p["seq"]], gens=p["gens"], value=p["value"] / c) for p in comp]
# display criterion (Appendix D): all complete class-level pathways with |C| >= 0.1 |c_{3,-3}|, here eight pathways,
# listed in the row order of Fig. 5(b) / Fig. S1
THRESH = 0.10
FIG5 = [(["ZZ", "YY"], "x^2y"), (["ZZ", "ZZ", "YY", "YY"], "x^2y"), (["ZZ", "ZZ", "YY", "YY"], "x^2y^3"),
        (["ZZ", "ZZ", "YY", "ZZ"], "x^2y"), (["ZZ", "YY", "YY", "ZZ"], "x^2y"), (["ZZ", "YY", "YY", "YY"], "x^2y"),
        (["ZZ", "XX"], "x^2y"), (["XX", "YY"], "x^2y")]
selected = [p for p in plist if abs(p["value"]) >= THRESH]
rank = lambda p: next(i for i, (g, t) in enumerate(FIG5) if p["gens"] == g and p["classes"][-1] == t)
assert len(selected) == len(FIG5) and all(any(p["gens"] == g and p["classes"][-1] == t for p in selected)
                                          for g, t in FIG5), "display criterion no longer selects the Fig. 5 pathways"
shown = sorted(selected, key=rank)
out["class_pathways"] = dict(search=res.summary(), tau=0.005, all=plist, figure=shown, display_threshold=THRESH,
                             figure_total=sum(p["value"] for p in shown),
                             two_transition_total=sum(p["value"] for p in shown if len(p["gens"]) == 2))
log("class pathways")

# operator-entry refinement of the eight displayed class pathways (Fig. S1)
grp = lambda i: max(i, B.mirror(i))
site_sum = lambda s: sum(int(x) for x in re.findall(r"-?\d+", s))
lab = lambda rows: "/".join(sorted({B.label(i) for i in rows}, key=lambda s: (len(s), site_sum(s), s)))
refined = []
for p in shown:
    pieces = pw.refine_class_pathway(fam, a0, w, B.class_id, [cid(k) for k in p["classes"]], p["gens"], T, grp, lab,
                                     cut=1e-5, c=c)
    refined.append(dict(classes=p["classes"], gens=p["gens"], value=p["value"],
                        refined_sum=sum(v for _, v in pieces), abs_sum=sum(abs(v) for _, v in pieces),
                        pieces=[dict(entries=e, value=v) for e, v in pieces]))
out["refinement"] = refined
log("refinement")

# operators near the readout as separate nodes (a different partition, Appendix B E)
hyb = B.class_id.copy()
for k, ops in enumerate((["Y0"], ["X0Z1", "X0Z-1"], ["Z0X1", "Z0X-1"])):
    hyb[[B.index(o) for o in ops]] = 10000 + k
rh = pw.class_pathways(fam, a0, w, hyb, T, tau=0.005, nt=201)
name = lambda k: {10000: "Y0", 10001: "X0Z+-1", 10002: "Z0X+-1"}.get(int(k), cl(k))
hp = sorted(rh.complete, key=lambda p: -abs(p["value"]))
hrows = [dict(nodes=[name(k) for k in p["seq"]], gens=p["gens"], value=p["value"] / c) for p in hp]
out["operator_node_partition"] = dict(search=rh.summary(), top=hrows[:10],
                                      ZZ_YY_route=sum(r["value"] for r in hrows if r["gens"] == ["ZZ", "YY"]
                                                      and r["nodes"] == ["Y0", "X0Z+-1", "x^2y"]))
log("operator-node partition")

# ---------------------------------------------------------------- sign reversal of the two-transition pathways
diag = {}
for g in (["ZZ", "YY"], ["ZZ", "XX"], ["XX", "YY"]):
    seq = [cid("y"), cid("xz"), cid("x^2y")]
    v = lambda **kw: pw.class_pathway_value(fam, a0, w, B.class_id, seq, g, T, **kw) / c
    diag[">".join(g)] = dict(exact=v(), terminal_costate=v(evolve_costate=False), no_propagators=v(propagators=False),
                             both=v(propagators=False, evolve_costate=False),
                             second_order=2 * w3 * T ** 2 / c * dict(ZZYY=-hzz * hyy, ZZXX=hzz * hxx, XXYY=hxx * hyy)[
                                 "".join(g)])
out["sign_diagnostics"] = diag
log("diagnostics")

# ---------------------------------------------------------------- first entry, joint decomposition, azimuthal order
fe = pw.first_entry(fam, a0, w, T, nt=401)
out["first_entry"] = dict(total=fe.total / c, by_entered_class=fe.by(lambda g, P, Q: cl(B.class_id[P])),
                          by_generator=fe.by_generator(), abs_operator_edges=fe.abs_sum(),
                          abs_class_edges=sum(abs(v) for v in fe.by(
                              lambda g, P, Q: (cl(B.class_id[Q]), g, cl(B.class_id[P]))).values()))
ent = out["first_entry"]["by_entered_class"]
out["first_entry"]["five_spin"] = ent.get("x^2y^3", 0) + ent.get("x^2yz^2", 0)
final = {cl(k): float(np.where(B.class_id == k, w, 0) @ m.aT) / c for k in np.unique(B.class_id[R])}
joint = pw.joint_first_entry_final_class(fam, a0, w, B.class_id, T, nt=401)
out["joint"] = dict(final_class=final, C={f"{cl(K) if K != 'zero-transition' else K}|{cl(Kp)}": v
                                          for (K, Kp), v in joint.items()})
sect = {}
for Kp in ("x^2y", "y^3"):
    for q, wq in charge_sectors(B, np.where(B.class_id == cid(Kp), w, 0.0)).items():
        sect[(Kp, q)] = wq
js = pw.joint_first_entry_final_class(fam, a0, w, B.class_id, T, nt=401, final_vectors=sect)
out["joint_azimuthal"] = {f"{cl(K)}|{Kp}|m={q}": v for (K, (Kp, q)), v in js.items() if K != "zero-transition"}
y3m3 = sum(v for (K, (Kp, q)), v in js.items() if Kp == "y^3" and q == 3 and K != "zero-transition")
out["joint_azimuthal_summary"] = dict(y3_m3_total=y3m3, y3_m3_from_x2y=js[(cid("x^2y"), ("y^3", 3))],
                                      fraction_from_x2y=js[(cid("x^2y"), ("y^3", 3))] / y3m3)
log("first entry and joint")

# pathway search for the final y^3 contribution alone (first-entry target set = y^3)
wy3 = np.where(B.class_id == cid("y^3"), w, 0.0)
ry = pw.class_pathways(fam, a0, wy3, B.class_id, T, tau=0.005, nt=201)
yp = sorted(ry.complete, key=lambda p: -abs(p["value"]))
out["y3_search"] = dict(search=ry.summary(), relative_to_c33=ry.c / c,
                        penultimate_classes=sorted({cl(p["seq"][-2]) for p in yp}),
                        top=[dict(classes=[cl(k) for k in p["seq"]], gens=p["gens"], value=p["value"] / c)
                             for p in yp[:10]])
log("y3 search")

# ---------------------------------------------------------------- interventions and exchange anisotropy
def intervention(mm):
    return dict(c33=mm.spectrum()[(3, -3)], **classification(mm, data))

out["interventions"] = {f"remove {k}": intervention(m.modified(couplings={k: 0.0})) for k in ("XX", "YY", "ZZ")}
Js, Ja = (hxx + hyy) / 2, (hxx - hyy) / 2
c_eta = lambda eta: m.modified(couplings={"XX": Js + eta * Ja, "YY": Js - eta * Ja}).spectrum()[(3, -3)]
h = 1e-4
out["anisotropy"] = dict(c_at_0=c_eta(0.0), linear_term=(c_eta(h) - c_eta(-h)) / (2 * h),
                         linear_fraction=(c_eta(h) - c_eta(-h)) / (2 * h) / c)
log("interventions")

# ---------------------------------------------------------------- product-state mean field
mf = meanfield_spectrum(hxx, hyy, hzz, T, m.projector, lmax=40)
x, wq = np.polynomial.legendre.leggauss(64)
ph = np.linspace(0, 2 * np.pi, 128, endpoint=False)
TH, PH = np.meshgrid(np.arccos(x), ph, indexing="ij")
nodes = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1).reshape(-1, 3)
W = np.outer(wq, np.full(128, 2 * np.pi / 128)).ravel()
fq = 0.5 * meanfield_xyz(hxx, hyy, hzz, T, nodes)[:, 1]
mf_power = float(W @ (fq - W @ fq / (4 * np.pi)) ** 2)
fc = 0.5 * meanfield_xyz(hxx, hyy, hzz, T, nc)[:, 1]
ft = 0.5 * meanfield_xyz(hxx, hyy, hzz, T, nt)[:, 1]
_, bmf, _ = best_bias(fc, yc)
Ts = 0.02
mf_small = meanfield_spectrum(hxx, hyy, hzz, Ts, m.projector, lmax=6)[(3, -3)]
ex_small = float(w @ expm_multiply(Ts * m.A, a0))
out["meanfield"] = dict(c33=mf[(3, -3)], target_power_fraction=mf[(3, -3)] ** 2 / mf_power,
                        fixed_bias=scores(ft + m.bias, yt), recalibrated=dict(bias=bmf, **scores(ft + bmf, yt)),
                        small_T=Ts, ratio_to_exact_small_T=mf_small / ex_small,
                        second_order_analytic=4 * w3 * (hxx - hyy) * (hzz - hxx))
log("mean field")
save(NAME, out)
