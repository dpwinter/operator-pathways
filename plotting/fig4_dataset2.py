"""Fig. 4: learned feature and the ZZ/YY pathway families of the Dataset II classifier. Writes figures/fig_dataset2.pdf."""
from _common import FIGURES, STEP, plotstyle, results, spectrum_dict

res = results("dataset_II")
top = res["pathway_search"]["top"]
paths = [next(dict(nodes=p["nodes"], steps=[STEP[g] for g in p["gens"]], value=p["value"]) for p in top
              if p["gens"] == [g]) for g in ("ZZ", "YY")]

plotstyle.setup()
fig, ax = plotstyle.figure_pt(388.8, 138.96)
plotstyle.spectrum(plotstyle.axes_pt(fig, 30.24, 30.24, 164.5, 92.6), spectrum_dict(res), (2, -1), step=0.05)
plotstyle.pathway_tree(ax, paths, xcols=[247.22, 306.45], ytop=73.72, ybot=47.82, box_left=346.0, box_width=33.12,
                       target=r"$n_yn_z$", box_pad=21.8)
plotstyle.panel_label(fig, 1.44, 128.1, "(a)")
plotstyle.panel_label(fig, 218.52, 128.1, "(b)")
plotstyle.save(fig, FIGURES / "fig_dataset2.pdf")
