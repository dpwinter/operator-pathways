"""Fig. 3: learned feature and dominant operator pathways of the Dataset I classifier. Writes figures/fig_dataset1.pdf."""
from _common import FIGURES, STEP, plotstyle, results, spectrum_dict

ORDER = [["Z", "X"], ["Z", "ZZ", "D"], ["ZZ", "D"], ["ZZ", "Z", "D"]]    # displayed pathways, top to bottom

res = results("dataset_I")
top = res["pathways"]["top"]
paths = [next(dict(nodes=p["nodes"], steps=[STEP[g] for g in p["gens"]], value=p["value"]) for p in top
              if p["gens"] == gens) for gens in ORDER]

plotstyle.setup()
fig, ax = plotstyle.figure_pt(504.0, 138.96)
plotstyle.spectrum(plotstyle.axes_pt(fig, 30.24, 30.24, 166.6, 93.0), spectrum_dict(res), (1, 0), step=0.1)
plotstyle.pathway_tree(ax, paths, xcols=[246.86, 305.98, 364.98, 423.93], ytop=99.62, ybot=21.92, box_left=463.68,
                       box_width=33.12, target=r"$n_z$")
plotstyle.panel_label(fig, 1.44, 128.1, "(a)")
plotstyle.panel_label(fig, 218.16, 128.1, "(b)")
plotstyle.save(fig, FIGURES / "fig_dataset1.pdf")
