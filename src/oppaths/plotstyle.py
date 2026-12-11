"""Black-and-white publication style of the paper figures: harmonic spectra and pathway trees.

All pathway-tree coordinates are given in points of the full figure (an axes spanning the figure with data
coordinates equal to points), which reproduces the geometry of the paper figures independently of the backend.
"""
from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

MINUS = "−"


def setup():
    """Latin Modern Roman text with Computer Modern math (falls back to the matplotlib default font)."""
    logging.getLogger("fontTools").setLevel(logging.ERROR)    # silence font-subsetting timestamp warnings
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("LM Roman 17", "Latin Modern Roman", "CMU Serif") if f in names), "DejaVu Serif")
    plt.rcParams.update({"font.family": family, "mathtext.fontset": "cm", "font.size": 8, "pdf.fonttype": 42,
                         "axes.linewidth": 0.6, "axes.unicode_minus": True})


def pct(v: float, digits: int = 0) -> str:
    return f"{100 * v:+.{digits}f}%".replace("-", MINUS)


def figure_pt(width: float, height: float):
    """Figure of the given size in points and a full-size invisible axes with point coordinates."""
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    ax.set_facecolor("none")
    return fig, ax


def axes_pt(fig, left, bottom, width, height):
    W, H = fig.get_size_inches() * 72
    return fig.add_axes([left / W, bottom / H, width / W, height / H])


def panel_label(fig, x, y, s, fontsize=9):
    W, H = fig.get_size_inches() * 72
    fig.text(x / W, y / H, s, fontsize=fontsize, va="baseline")


# ============================================================================================= spectrum
def spectrum(ax, spec: dict, target, n: int = 10, include_constant: bool = True, step: float = 0.05,
             fontsize: float = 7):
    """Bar chart of the ``n`` largest harmonic coefficients: target black, constant Y_{0,0} white, others grey."""
    items = [(k, v) for k, v in spec.items() if include_constant or k != (0, 0)]
    top = sorted(items, key=lambda kv: -abs(kv[1]))[:n]
    for i, (k, v) in enumerate(top):
        if k == (0, 0):
            ax.bar(i, v, width=0.7, color="white", edgecolor="k", lw=0.6, zorder=2)
        else:
            ax.bar(i, v, width=0.7, color="k" if k == tuple(target) else "0.6", lw=0, zorder=2)
    ax.axhline(0, color="k", lw=0.6, zorder=3)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels([f"$Y_{{{l},{m}}}$" for (l, m), _ in top], rotation=90, fontsize=fontsize)
    ax.set_xlim(-0.6, len(top) - 0.4)
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace("-", MINUS) if step < 0.1
                                               else f"{v:.1f}".replace("-", MINUS)))
    ax.set_ylabel(r"$c_\alpha$", fontsize=8, labelpad=1)
    ax.tick_params(length=2, width=0.5, labelsize=fontsize, pad=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return top


# ============================================================================================= pathway trees
def lw_of(w: float, cap: float | None = 3.0) -> float:
    """Arrow width (points) from the absolute contribution (fraction of c_alpha), capped at ``cap`` pt (None: no cap)."""
    lw = 0.4 + 2.2 * w
    return lw if cap is None else min(cap, lw)


def _ms_of(lw: float) -> float:
    return 7 + 2.05 * lw


_AST = "-|>,head_length=0.4,head_width=0.24"


def arrow(ax, x0, y0, x1, y1, lw, negative=False, z=2):
    if negative:                    # dashed shaft and a solid head piece
        L = 0.4 * _ms_of(lw)
        ux, uy = x1 - x0, y1 - y0
        d = np.hypot(ux, uy)
        xm, ym = x1 - L * ux / d, y1 - L * uy / d
        ax.plot([x0, xm], [y0, ym], color="k", lw=lw, ls=(0, (3, 1.6)), solid_joinstyle="round", zorder=z)
        x0, y0 = xm, ym
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=_AST, mutation_scale=_ms_of(lw), lw=lw, color="k",
                                 shrinkA=0, shrinkB=0, zorder=z, capstyle="round" if negative else "butt"))


def _layout(paths, order: str = "first"):
    """Prefix tree of (node, step) sequences; leaves are the given pathways.

    ``order="first"``: children in first-appearance order. ``order="spread"``: the pathway ending at this node with the
    largest signed weight first, then the subtrees by decreasing absolute weight, then the remaining pathways ending here
    in decreasing signed weight (Fig. 5)."""
    rows, pos, edges = [], {}, []

    def kids(prefix):
        n, out = len(prefix), {}
        for k, p in enumerate(paths):
            if tuple(zip(p["nodes"][:n], [""] + p["steps"][:n - 1])) != prefix:
                continue
            key = prefix + ((p["nodes"][n], p["steps"][n - 1]),)
            if len(p["nodes"]) == n + 1:
                out[key + (("#", k),)] = abs(p["value"])
            else:
                out[key] = out.get(key, 0.0) + abs(p["value"])
        if order == "first":
            return list(out.items())
        leaves = sorted([kv for kv in out.items() if kv[0][-1][0] == "#"],
                        key=lambda kv: -paths[kv[0][-1][1]]["value"])          # signed, largest first
        subs = sorted([kv for kv in out.items() if kv[0][-1][0] != "#"], key=lambda kv: -kv[1])
        return leaves[:1] + subs + leaves[1:]

    def dfs(prefix, depth):
        ys = []
        for key, w in kids(prefix):
            if key[-1][0] == "#":
                k = key[-1][1]
                node = key[:-1]
                r = len(rows)
                rows.append(k)
                pos[node] = (depth, r, k)
                edges.append((prefix, node, w, key[-2][1]))
                ys.append(r)
            else:
                r = dfs(key, depth + 1)
                edges.append((prefix, key, w, key[-1][1]))
                ys.append(r)
        r = float(np.mean(ys))
        pos.setdefault(prefix, (depth - 1, r, None))
        return r

    dfs(((paths[0]["nodes"][0], ""),), 1)
    return rows, pos, edges


def pathway_tree(ax, paths, xcols, ytop, ybot, box_left, box_width, target, total=None, node_fs=7.5, edge_fs=6.8,
                 pct_fs=7, target_fs=8.5, box_pad=15.48, order="first", lw_cap=3.0):
    """Draw dominant pathways as a prefix tree in Heisenberg order, ending in the grey target box.

    ``paths``: list of ``dict(nodes=[tex, ...], steps=[tex, ...], value=fraction of c)`` in row order.
    ``xcols``: x centre of the nodes at each depth; ``ytop``/``ybot``: y of the first/last row (points)."""
    rows, pos, edges = _layout(paths, order)
    n = len(rows)
    dy = (ytop - ybot) / max(n - 1, 1)
    Y = lambda r: ytop - r * dy
    total = sum(p["value"] for p in paths) if total is None else total
    ax.add_patch(FancyBboxPatch((box_left, ybot - box_pad), box_width, ytop - ybot + 2 * box_pad,
                                boxstyle="round,pad=0,rounding_size=3.6", fc="#ececec", ec="none", zorder=0))
    ym = (ytop + ybot) / 2
    ax.text(box_left + 0.30 * box_width, ym, target, rotation=90, ha="center", va="center", fontsize=target_fs)
    ax.text(box_left + 0.74 * box_width, ym, f"total {pct(total)}", rotation=90, ha="center", va="center", fontsize=7.5)
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    ext = {}
    for key, (c, r, k) in pos.items():
        root = len(key) == 1
        t = ax.text(xcols[c], Y(r), key[-1][0], ha="center", va="center", fontsize=node_fs, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="k", lw=1.4 if root else 0.6))
        bb = t.get_bbox_patch()
        t.draw(rend)
        e = inv.transform(bb.get_window_extent(rend))
        ext[key] = (e[0, 0], e[1, 0], 0.7 if root else 0.3)
    for parent, child, w, lab in edges:
        l0, r0, h0 = ext[parent]
        l1, r1, h1 = ext[child]
        y0, y1 = Y(pos[parent][1]), Y(pos[child][1])
        arrow(ax, r0 + h0 + 0.9, y0, l1 - 1.4, y1, lw_of(w, lw_cap))
        ax.text((r0 + l1) / 2, (y0 + y1) / 2, lab, ha="center", va="center", fontsize=edge_fs, zorder=4,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
    for key, (c, r, k) in pos.items():
        if k is None:
            continue
        v = paths[k]["value"]
        l, rr, h = ext[key]
        y = Y(r)
        xs = rr + h + 1.1
        arrow(ax, xs, y, box_left, y, lw_of(abs(v), lw_cap), v < 0)
        ax.text((xs + box_left) / 2, y + 6.77, pct(v), ha="center", va="baseline", fontsize=pct_fs)
    return rows


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
