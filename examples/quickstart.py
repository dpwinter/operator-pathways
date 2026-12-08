"""Quick start: analyse a trained classifier with oppaths.

    python examples/quickstart.py        (about one minute)

1. load a model (or define your own), 2. extract its harmonic spectrum, 3. check the costate identities,
4. decompose a selected harmonic coefficient by first entry and into operator pathways.
"""
from pathlib import Path

from oppaths import FeatureDynamics, SpinRingModel, first_entry, load_model, operator_pathways
from oppaths.pathways import combine_mirror, resolve_generators

MODELS = Path(__file__).resolve().parents[1] / "models"

# ---------------------------------------------------------------- 1. the Dataset II classifier of the paper
m = load_model("II", MODELS)
print(m.name, "| families:", list(m.generator_families), "| target harmonic:", m.target)

# ---------------------------------------------------------------- 2. learned features
spec = m.spectrum()
top = sorted(spec.items(), key=lambda kv: -abs(kv[1]))[:5]
print("largest harmonic coefficients:", ", ".join(f"Y{l},{mm} = {v:+.4f}" for (l, mm), v in top))

# ---------------------------------------------------------------- 3. feature-conditioned costate
fd = FeatureDynamics(m.generator_families, m.a0, m.w(), m.T, nt=201)
print("c_alpha =", round(fd.c, 6), "| identity residuals:", {k: f"{v:.1e}" for k, v in fd.check_identities().items()
                                                            if k != "c"})

# ---------------------------------------------------------------- 4. first entry and operator pathways
fe = first_entry(m.generator_families, m.a0, m.w(), m.T)
print("first entry by generator (% of c):", {k: round(100 * v, 2) for k, v in fe.by_generator().items()})
res = operator_pathways(m.generator_families, m.a0, m.w(), m.T, tau=0.01, nt=201)
B = m.basis
for p in combine_mirror(resolve_generators(res, m.generator_families), B)[:4]:
    steps = "".join(f" -{g}-> {B.label(i)}" for g, i in zip(p["gens"], p["seq"][1:]))
    print(f"  {100 * p['value']:+7.2f}%  {B.label(p['seq'][0])}{steps}   (+- mirror image)")

# ---------------------------------------------------------------- your own model
own = SpinRingModel(name="example", N=4, T=1.5, readout={"X0": 0.5}, target=(2, -1),
                    hamiltonian={"ZZ": dict(coef=-1.0, term={"Z0Z1": 1}), "YY": dict(coef=-0.4, term={"Y0Y1": 1})},
                    jumps=[{"Z0": 0.3}])
print("own model: c_{2,-1} =", round(own.coefficient(), 5), "| QuTiP check:",
      round(float(own.simulate([[0, 0.6, 0.8]])[0] - own.output([[0, 0.6, 0.8]], bias=0.0)[0]), 12))
