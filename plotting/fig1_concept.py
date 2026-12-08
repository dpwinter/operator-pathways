"""Fig. 1: schematic overview of the framework, illustrated for Dataset II. Writes figures/fig_concept.pdf.

Panels (a) and (b) are schematics (fixed geometry, no data); panel (c) shows the two Dataset II pathway families
from results/dataset_II.json. The faint background arrows of panel (b) use fixed pseudo-random weights."""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.path import Path
from matplotlib.patches import PathPatch

from _common import FIGURES, STEP, plotstyle, results

BLUE = np.array([0.1294117647, 0.4, 0.6745098039])
ORANGE = np.array([0.8509803922, 0.3725490196, 0.0549019608])
COLS = [143.50, 169.58, 207.92, 234.00, 260.08, 298.42, 324.50]          # x of the operator columns (points)
ROWS = [118.67, 98.39, 78.10, 57.81, 37.53]                              # y of the Pauli strings
DOTS = [(169.58, 207.92, 183.38, 194.12), (260.08, 298.42, 273.88, 284.62)]   # gaps drawn with an ellipsis
R0, RP = 2.55, 7.25                                                      # circle radii (P at column 3, row 2)


def tint(c, w):
    return tuple((1 - w) * np.ones(3) + w * c)


def seg(ax, p0, p1, lw, color, head, z):
    style = "-|>,head_length=0.4,head_width=0.25" if head else "-"
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=4.6 + 2.67 * lw, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=z, capstyle="butt", joinstyle="miter"))


def link(ax, c0, r0, c1, r1, w, base, z=2):
    """Arrow from column c0/row r0 to column c1/row r1 with weight w (width 0.5 + w, colour tinted by w).
    Through an ellipsis gap the arrow is split in two pieces; arrows into P end at the large circle."""
    p0, p1 = np.array([COLS[c0], ROWS[r0]]), np.array([COLS[c1], ROWS[r1]])
    rad1 = RP if (c1 == 3 and r1 == 2) else R0
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    a, b = p0 + 4.5 * u, p1 - (rad1 + 0.6 + 1.84 * (0.5 + w)) * u
    lw, col = 0.5 + w, tint(base, w)
    gap = next((g for g in DOTS if {COLS[c0], COLS[c1]} == {g[0], g[1]}), None)
    if gap is None:
        seg(ax, a, b, lw, col, True, z)
        return
    xa, xb = (gap[2], gap[3]) if p1[0] > p0[0] else (gap[3], gap[2])
    ya = p0[1] + (xa - p0[0]) * (p1[1] - p0[1]) / (p1[0] - p0[0])
    yb = p0[1] + (xb - p0[0]) * (p1[1] - p0[1]) / (p1[0] - p0[0])
    seg(ax, a, (xa, ya), lw, col, False, z)
    seg(ax, (xb, yb), b, lw, col, True, z)


def panel_a(ax):
    ax.plot([17.28, 17.28], [25.92, 112.32], color="k", lw=0.8, solid_capstyle="projecting")
    ax.plot([17.28, 110.88], [25.92, 25.92], color="k", lw=0.8, solid_capstyle="projecting")
    tops = [107.729, 52.564, 47.172, 46.213, 46.139, 31.540, 44.712]
    for k, top in enumerate(tops):
        x = 21.0893 + 10.8837 * k
        fc = "k" if k == 0 else ("white" if k == 4 else "0.6")
        ax.add_patch(Rectangle((x, 38.788), 7.6186, top - 38.788, fc=fc, ec="k" if k == 4 else "none",
                               lw=0.6 if k == 4 else 0, zorder=2))
    ax.plot([17.28, 110.88], [38.788, 38.788], color="k", lw=0.6, zorder=3)
    ax.text(98.36, 41.65, r"$\cdots$", fontsize=9)
    ax.text(59.58, 16.48, r"$Y_\alpha$", fontsize=8)
    ax.text(12.28, 65.12, r"$c_\alpha$", fontsize=8, rotation=90, rotation_mode="anchor")


def panel_b(ax):
    rng = np.random.default_rng(7)
    for c in range(6):                                        # all transitions between neighbouring columns
        for r0 in range(5):
            for r1 in range(5):
                p0, p1 = (COLS[c], ROWS[r0]), (COLS[c + 1], ROWS[r1])
                gap = next((g for g in DOTS if g[0] == p0[0]), None)
                if gap is None:
                    ax.plot(*zip(p0, p1), color="k", alpha=0.1, lw=0.4, zorder=1)
                    continue
                f = lambda x: p0[1] + (x - p0[0]) * (p1[1] - p0[1]) / (p1[0] - p0[0])
                ax.plot([p0[0], gap[2]], [p0[1], f(gap[2])], color="k", alpha=0.1, lw=0.4, zorder=1)
                ax.plot([gap[3], p1[0]], [f(gap[3]), p1[1]], color="k", alpha=0.1, lw=0.4, zorder=1)
    faint = lambda: float(rng.uniform(0.06, 0.25))
    # highlighted chains: strong (w = 1) and light (w = 0.55)
    hb = {(0, 3, 1, 3): 1.0, (1, 3, 2, 3): 1.0, (2, 3, 3, 2): 1.0, (0, 3, 1, 2): 0.55, (1, 2, 2, 2): 0.55, (2, 2, 3, 2): 0.55}
    ho = {(6, 2, 5, 2): 1.0, (5, 2, 4, 2): 1.0, (4, 2, 3, 2): 1.0, (6, 1, 5, 1): 0.55, (5, 1, 4, 1): 0.55, (4, 1, 3, 2): 0.55}
    for r1 in (0, 1, 4):
        link(ax, 0, 3, 1, r1, faint(), BLUE)
    for r0 in range(5):
        for r1 in range(5):
            if (1, r0, 2, r1) not in hb:
                link(ax, 1, r0, 2, r1, faint(), BLUE)
            if (5, r0, 4, r1) not in ho:
                link(ax, 5, r0, 4, r1, faint(), ORANGE)
    for r0 in (1, 4):
        link(ax, 2, r0, 3, 2, faint(), BLUE)
    for r0 in (0, 1, 2, 4):
        for r1 in range(5):
            if (6, r0, 5, r1) not in ho:
                link(ax, 6, r0, 5, r1, faint(), ORANGE)
    for r0 in (0, 3, 4):
        link(ax, 4, r0, 3, 2, faint(), ORANGE)
    for key, wgt in hb.items():
        link(ax, *key, wgt, BLUE, z=3)
    for key, wgt in ho.items():
        link(ax, *key, wgt, ORANGE, z=3)
    for c, x in enumerate(COLS):
        for r, y in enumerate(ROWS):
            if c == 3 and r == 2:
                ax.add_patch(Circle((x, y), RP, fc="white", ec="k", lw=1.6, zorder=5))
                ax.text(230.5, 75.20, "$P$", fontsize=9.5, zorder=6)
                continue
            fc = "white"
            if c == 0 and r == 3:
                fc = tuple(BLUE)
            if c == 6 and r != 3:
                fc = tuple(ORANGE)
            ax.add_patch(Circle((x, y), R0, fc=fc, ec="k", lw=0.6, zorder=5))
        ax.text(x - 2.5, 20.48, r"$\vdots$", fontsize=8)
    for x0 in (184.75, 275.25):
        for y in ROWS:
            ax.text(x0, y - 2.44, r"$\cdots$", fontsize=8)
    for xl in (134.3, 315.3):                                 # boxes around the readout and projection columns
        v = [(xl, 17.85), (xl, 122.93), (xl, 125.37), (xl + 3.68, 125.37), (xl + 14.72, 125.37), (xl + 18.4, 125.37),
             (xl + 18.4, 122.93), (xl + 18.4, 17.85)]
        codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO]
        ax.add_patch(PathPatch(Path(v, codes), fc="none", ec="k", lw=0.9, zorder=4))
    ax.text(138.50, 128.20, "$M$", fontsize=10)
    ax.text(318.0, 128.23, r"$\mathbf{w}_\alpha$", fontsize=10)
    ax.text(206.64, 129.33, "$a_P(t)$", fontsize=10, color=tuple(BLUE))
    ax.text(228.96, 129.33, r"$\lambda_{\alpha,P}(t)$", fontsize=10, color=tuple(ORANGE))
    ax.add_patch(FancyArrowPatch((139.36, 9.13), (330.99, 9.13), arrowstyle="-|>,head_length=0.4,head_width=0.225",
                                 mutation_scale=8, lw=0.7, color="k", shrinkA=0, shrinkB=0))
    for x, s in ((141.5, "$0$"), (232.5, "$t$"), (322.0, "$T$")):
        ax.text(x, 0.657, s, fontsize=7.5)


plotstyle.setup()
fig, ax = plotstyle.figure_pt(504.0, 140.4)
panel_a(ax)
panel_b(ax)
top = results("dataset_II")["pathway_search"]["top"]
paths = [next(dict(nodes=p["nodes"], steps=[STEP[g] for g in p["gens"]], value=p["value"]) for p in top
              if p["gens"] == [g]) for g in ("ZZ", "YY")]
plotstyle.pathway_tree(ax, paths, xcols=[364.94, 424.17], ytop=78.75, ybot=52.85, box_left=463.72, box_width=33.12,
                       target=r"$n_yn_z$", box_pad=21.8)
for x, s in ((0, "(a)"), (122.4, "(b)"), (336.24, "(c)")):
    ax.text(x, 132.12, s, fontsize=8.5)
plotstyle.save(fig, FIGURES / "fig_concept.pdf")
