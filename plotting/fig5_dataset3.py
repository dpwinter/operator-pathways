"""Fig. 5: learned feature and dominant class-level pathways of the Dataset III classifier.

Panel (b) shows all class-level pathways with |C| >= 0.1 |c_{3,-3}| (eight pathways; the same display criterion as
for Datasets I and II, see reproduce/dataset_III.py). Writes figures/fig_dataset3.pdf.

Usage: python plotting/fig5_dataset3.py [--unrounded]
By default the figure is drawn from results/dataset_III.json (printed, rounded couplings). With --unrounded it is drawn
from results/dataset_III_unrounded.json, which reproduces the paper figure exactly."""
from _common import FIGURES, STEP, plotstyle, results, spectrum_dict

res = results("dataset_III")


def node(classes, gens, k):
    """Nodes near the readout are single operators (Y_0) or mirror pairs; later nodes are encoding classes."""
    if k == 0:
        return "$Y_0$"
    if gens[:k] == ["ZZ"]:
        return r"$X_0Z_{\pm1}$"
    if gens[:k] == ["XX"]:
        return r"$Z_0X_{\pm1}$"
    return "$" + classes[k] + "$"


paths = [dict(nodes=[node(p["classes"], p["gens"], k) for k in range(len(p["classes"]))],
              steps=[STEP[g] for g in p["gens"]], value=p["value"]) for p in res["class_pathways"]["figure"]]

W, H = 504.0, 178.96
plotstyle.setup()
fig, ax = plotstyle.figure_pt(W, H)
plotstyle.spectrum(plotstyle.axes_pt(fig, 30.24, 39.44, 110.88, 114.48), spectrum_dict(res), (3, -3),
                   include_constant=False, step=0.05)
plotstyle.pathway_tree(ax, paths, xcols=[187.92, 246.96, 307.72, 366.72, 424.08], ytop=141.88, ybot=19.80,
                       box_left=463.68, box_width=33.12, target=r"$3n_x^2n_y-n_y^3$", order="spread", lw_cap=None)
plotstyle.panel_label(fig, 1.44, H - 10.845, "(a)")
plotstyle.panel_label(fig, 159.12, H - 10.845, "(b)")
plotstyle.save(fig, FIGURES / "fig_dataset3.pdf")
