# operator-pathways

Code for the paper

> D. Winter, F. Dell'Anna, L. Bödeker, S. Kochsiek, M. Boneberg, I. Lesanovsky, and M. Müller,
> *Mechanistic Interpretability of Quantum Models through Operator Pathways*.

The package `oppaths` implements the framework of the paper for quantum classifiers whose dynamics is a Lindblad
(or purely unitary) evolution of N qubits:

1. **Learned features.** The Heisenberg-evolved readout `O(T)` is expanded in Pauli strings. For identical
   product-state inputs the classifier output is a polynomial on the Bloch sphere and is expanded exactly in real
   spherical harmonics `c_α`.
2. **Feature-conditioned costates.** `λ_α(t) = e^{(T-t)Aᵀ} w_α` assigns every Pauli string a signed contribution
   `π_{α,P}(t) = a_P(t) λ_{α,P}(t)` with `Σ_P π_{α,P}(t) = c_α` at all times.
3. **Operator currents.** The contributions are redistributed by generator-resolved directed transfers
   `F^{(j)}_{Q→P} = λ_P A^{(j)}_{PQ} a_Q` (Hamiltonian families and the complete dissipator `D`).
4. **Operator pathways.** Recursive first-entry restrictions and backward loop erasure give ordered pathways of
   Pauli strings (or encoding classes) whose signed contributions sum exactly to `c_α`.

All quantum dynamics is built with [QuTiP](https://qutip.org) (Hamiltonians, jump operators, Liouvillians) and
transformed into the Pauli-space generator `A_PQ = 2^{-N} Tr[P L†(Q)]`. The exact calculations use N = 6 spins
(Pauli space of dimension 4⁶ = 4096); results are checked against `qutip.mesolve`.

## Installation

```bash
git clone https://github.com/dpwinter/operator-pathways.git
cd operator-pathways
pip install -e ".[figures,test]"
```

Requires Python ≥ 3.10, NumPy, SciPy ≥ 1.15, Matplotlib and QuTiP ≥ 5 (`shapely` only for Fig. 2).

## Quick start

```python
from oppaths import load_model, first_entry, operator_pathways
from oppaths.pathways import resolve_generators, combine_mirror

m = load_model("II")                       # Dataset II classifier (models/dataset_II.json)
print(m.coefficient())                     # c_{2,-1} = 0.1875
res = operator_pathways(m.generator_families, m.a0, m.w(), m.T, tau=0.01)
for p in combine_mirror(resolve_generators(res, m.generator_families), m.basis)[:2]:
    print(p["gens"], [m.basis.label(i) for i in p["seq"]], f"{100 * p['value']:+.2f}%")
# ['ZZ'] ['X0', 'Y0Z1'] +172.24%     (both orientations Y0Z+-1 combined)
# ['YY'] ['X0', 'Z0Y1'] -71.23%      (both orientations Z0Y+-1 combined)
```

`examples/quickstart.py` runs the complete analysis on one model and shows how to define a new model.

## Repository layout

```
operator-pathways/
├── src/oppaths/              the framework (independent of the datasets)
│   ├── pauli.py              Pauli basis, labels, encoding classes, QuTiP superoperator -> Pauli generator A
│   ├── models.py             translation-invariant spin-ring classifiers (QuTiP), JSON model files
│   ├── features.py           product encoding, real spherical harmonics, projection vectors w_α, datasets
│   ├── costate.py            amplitudes a(t), costates λ(t), contributions π, transfers F, currents J
│   ├── pathways.py           first entry, operator- and class-level pathway searches, refinement, joint decomposition
│   ├── analysis.py           classification, short-time expansions, interventions, azimuthal sectors, mean field
│   ├── training.py           training with exact costate gradients (used for Dataset III)
│   └── plotstyle.py          black-and-white figure style, harmonic spectra, pathway trees
├── models/                   dataset_I.json, dataset_II.json, dataset_III.json (parameters of Appendix D)
├── reproduce/                scripts that use oppaths to compute every number of the paper -> results/*.json
├── results/                  precomputed results and paper_comparison.md
├── plotting/                 one script per figure, reading results/*.json -> figures/*.pdf
├── figures/                  precomputed figures
├── examples/quickstart.py
└── tests/                    exact identities and paper values (pytest)
```

## Reproducing the paper

```bash
python reproduce/run_all.py           # all results, comparison with the paper and all figures (~35 min)
python reproduce/run_all.py --full    # additionally the long pathway searches of Appendix D F (~20 min more)
pytest                                # tests (~2 min; pytest -m "not slow" skips the pathway searches)
```

Single steps can be run separately:

| Script | Content | Output | Time* |
|---|---|---|---|
| `reproduce/train_dataset_III.py` | retraining of the Dataset III classifier (App. D C) | `results/train_dataset_III.json` | 10 s |
| `reproduce/dataset_I.py [--bounds]` | Sec. III A, Apps. D E–G | `results/dataset_I.json` | 1 min (+15 min) |
| `reproduce/dataset_II.py [--fine]` | Sec. III B, Apps. D E–G | `results/dataset_II.json` | 2 min (+4 min) |
| `reproduce/dataset_III.py [--unrounded]` | Sec. III C, Apps. B E, D F–G (`--unrounded`: retrained couplings before rounding) | `results/dataset_III[_unrounded].json` | 12 min |
| `reproduce/compare_to_paper.py` | all quoted numbers vs. results | `results/paper_comparison.md` | – |
| `plotting/make_all.py [--unrounded]` | all figures (`--unrounded`: Dataset III figures from the unrounded couplings) | `figures/*.pdf` | 30 s |

\*on two CPU cores.

| Figure | Script | File |
|---|---|---|
| Fig. 1 | `plotting/fig1_concept.py` | `figures/fig_concept.pdf` |
| Fig. 2 | `plotting/fig2_datasets.py` | `figures/fig_datasets.pdf` |
| Fig. 3 | `plotting/fig3_dataset1.py` | `figures/fig_dataset1.pdf` |
| Fig. 4 | `plotting/fig4_dataset2.py` | `figures/fig_dataset2.pdf` |
| Fig. 5 | `plotting/fig5_dataset3.py` | `figures/fig_dataset3.pdf` |
| Fig. S1 | `plotting/figS1_refinement.py` | `figures/fig_ds3_operator_refinement.pdf` |

Fig. 5(b) shows all class-level pathways with |C| ≥ 0.1 |c_{3,−3}| (eight pathways, 83% of c_{3,−3}), the same
display criterion as for Datasets I and II; Fig. S1 resolves the entry operators of these eight pathways. The figures
in `figures/` were drawn with `python plotting/make_all.py --unrounded`; Fig. 5 is then identical to the paper figure.
With the rounded couplings, the Dataset III values change in the last digit and, in Fig. S1, two nearly equal
contributions (2.64% and 2.62%) of the ZZ–ZZ–YY–YY → x²y³ pathway swap order.

## Models

The JSON files in `models/` contain the trained parameters exactly as printed in Appendix D of the paper (Hamiltonian
families, jump operators, evolution time, readout and classical bias). Each Hamiltonian family, e.g.
`"ZZ": {"coef": -1.08, "term": {"Z0Z1": 1}}`, is one translation-invariant term `h Σ_i Z_i Z_{i+1}` and one generator
label of the pathway analysis; each entry of `"jumps"` is one complete jump operator, translated over all sites.

* **Datasets I and II.** The classifiers were trained in earlier work with a collision-model protocol; this repository
  contains the trained parameters and the complete exact analysis on N = 6 spins, not the original training.
* **Dataset III.** `reproduce/train_dataset_III.py` retrains the classifier from the initialization of Appendix D C
  and recovers the couplings h_xx = −0.18016, h_yy = 0.52814, h_zz = 0.69345 (−0.180, 0.528, 0.693 as printed).
  The analysis uses the printed (rounded) couplings. A few Dataset III values therefore differ from the paper in the
  last printed digit; `results/paper_comparison.md` lists them together with the values for the unrounded couplings
  (`python reproduce/dataset_III.py --unrounded`).

## Conventions

* Pauli strings are indexed by `Σ_k μ_k 4^{N-1-k}` with `μ_k ∈ {I, X, Y, Z}` on site `k` (site 0 = readout site,
  leftmost tensor factor as in `qutip.tensor`). Labels such as `Y0Z-1` give sites relative to the readout site.
* `A_PQ = 2^{-N} Tr[P L†(Q)]`: column `Q` is the operator that is transformed, row `P` the result.
* Real spherical harmonics with the Condon–Shortley phase, `Y_{1,0} ∝ n_z`, `Y_{2,-1} ∝ n_y n_z`,
  `Y_{3,-3} ∝ 3n_x² n_y − n_y³` (Appendix A).
* Pathway integrals use Simpson's rule on 201–401 point grids; the time-ordered convolutions use exact propagation
  with trapezoidal sources. Searches report a closure `(complete + pruned + unexpanded)/c` that is 1 up to the
  time discretization.
* Datasets: calibration set 4000 states (seed 7), test set 20000 states (seed 22), Dataset III training set
  4000 states (seed 101), sampled as described in Appendix D D (`oppaths.features.sample_dataset`).

## License

MIT, see `LICENSE`.
