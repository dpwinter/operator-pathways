"""Dataset I (linear feature Y_{1,0}): spectrum, classification, operator pathways, first-entry decomposition and
generator interventions (Sec. III A, Appendix D). Writes results/dataset_I.json.

Usage:  python reproduce/dataset_I.py [--bounds]
``--bounds`` additionally runs the pathway searches at cutoffs 1%, 0.5% and 0.25% of |c| used for the lower bounds on
the absolute omitted contribution (Appendix D F); this takes about an hour.
"""
import sys

import numpy as np

from common import Timer, classification, datasets, model, node_tex, save
from oppaths import pathways as pw
from oppaths.analysis import harmonic_response, scores
from oppaths.costate import FeatureDynamics

log = Timer()
m = model("I")
B = m.basis
fam, a0, w, T = m.generator_families, m.a0, m.w(), m.T
out = dict(model=m.to_dict())

# ---------------------------------------------------------------- spectrum, classification, feature sufficiency
spec = m.spectrum()
c = spec[(1, 0)]
out["spectrum"] = {f"{l},{mm}": v for (l, mm), v in spec.items()}
out["c10"], out["c00"] = c, spec[(0, 0)]
out["c00_Y00"] = spec[(0, 0)] / np.sqrt(4 * np.pi)
data = datasets("I")
(nc, yc), (nt, yt) = data
out["classification"] = classification(m, data)
Ys = lambda keep, n: harmonic_response(spec, keep, n)
out["harmonic_truncation"] = {
    "Y00+Y10, original bias": scores(Ys([(0, 0), (1, 0)], nt) + m.bias, yt),
    "Y10 only, zero offset": scores(Ys([(1, 0)], nt), yt),
    "Y10 only, original bias": scores(Ys([(1, 0)], nt) + m.bias, yt)}
out["harmonic_reconstruction_error"] = float(np.max(np.abs(Ys(list(spec), nt) + m.bias - m.output(nt))))
log("spectrum and classification")

# ---------------------------------------------------------------- consistency with QuTiP and exact identities
n_chk = nt[:5]
out["qutip_check"] = dict(max_abs_diff=float(np.max(np.abs(m.simulate(n_chk) - m.output(n_chk, 0.0)))))
out["identities"] = FeatureDynamics(fam, a0, w, T, nt=201).check_identities()
log("checks")

# ---------------------------------------------------------------- first-entry decomposition
fe = pw.first_entry(fam, a0, w, T, nt=401)
single_Z = {i: B.site(int(np.flatnonzero(B.idx[i])[0])) for i in range(B.dim)
            if B.weight[i] == 1 and B.idx[i][np.flatnonzero(B.idx[i])[0]] == 3}
origin = fe.by(lambda g, P, Q: f"Z at distance {abs(single_Z[P])}" if P in single_Z else "other target operators")
out["first_entry"] = dict(total=fe.total / c, by_generator=fe.by_generator(), by_origin=origin)
log("first entry")

# ---------------------------------------------------------------- operator pathways (Fig. 3b)
res = pw.operator_pathways(fam, a0, w, T, tau=0.02, nt=201)
paths = pw.combine_mirror(pw.resolve_generators(res, fam), B)
shown = paths[:4]
out["pathways"] = dict(search=res.summary(), tau=0.02,
                       top=[dict(nodes=[node_tex(B, i) for i in p["seq"]], labels=[B.label(i) for i in p["seq"]],
                                 gens=p["gens"], value=p["value"]) for p in paths[:20]],
                       shown_total=sum(p["value"] for p in shown), remainder=1 - sum(p["value"] for p in shown))
log("pathways")
if "--bounds" in sys.argv:
    out["absolute_omitted_bounds"] = {}
    for tau in (0.01, 0.005, 0.0025):
        r = pw.operator_pathways(fam, a0, w, T, tau=tau, nt=201, max_nodes=100000)
        gp = pw.resolve_generators(r, fam)
        keys = {(tuple(q["seq"]), tuple(p["gens"])) for p in shown for q in p["members"]}
        omitted = sum(abs(q["value"]) for q in gp if (tuple(q["seq"]), tuple(q["gens"])) not in keys)
        omitted_mirror = sum(abs(q["value"]) for q in pw.combine_mirror(gp, B)[4:])
        branches = (sum(map(abs, r.pruned)) + sum(map(abs, r.unexpanded))) / abs(r.c)
        out["absolute_omitted_bounds"][f"{tau:g}"] = dict(lower_bound=omitted + branches,
                                                          lower_bound_mirror_combined=omitted_mirror + branches,
                                                          **r.summary())
        log(f"bounds tau={tau}: {omitted + branches:.2f} (mirror-combined pathways {omitted_mirror + branches:.2f})")

# ---------------------------------------------------------------- dissipative identity components D^dag(P) -> I
AD = fam["D"]
I0 = B.index({})
out["dissipator_identity_components"] = {lab: float(AD[I0, B.index(lab)]) for lab in ("X0", "Y0", "Z0")}

# ---------------------------------------------------------------- generator interventions (Appendix D G)
def intervention(mm):
    s = mm.spectrum()
    return dict(c10=s[(1, 0)], c00=s[(0, 0)], **classification(mm, data))

unital = [{k: (v[0] if isinstance(v, list) else v) for k, v in m.jumps[0].items()}]
out["interventions"] = {
    "remove ZZ": intervention(m.modified(couplings={"ZZ": 0.0})),
    "remove all jumps": intervention(m.modified(jumps=[])),
    "unital jumps (a8 = a10 = 0)": intervention(m.modified(jumps=unital)),
    "remove Z field": intervention(m.modified(couplings={"Z": 0.0}))}
coh = m.modified(couplings={"X": np.pi / (2 * np.sqrt(2)), "Z": np.pi / (2 * np.sqrt(2)), "XX": 0.0, "YY": 0.0,
                            "ZZ": 0.0}, jumps=[])
out["local_coherent_solution"] = dict(c10=coh.spectrum()[(1, 0)], c00=coh.spectrum()[(0, 0)],
                                      zero_offset=scores(coh.output(nt, 0.0), yt))
log("interventions")
save("dataset_I", out, optional=("absolute_omitted_bounds",))
