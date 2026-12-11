"""Fig. S1: operator-entry refinement of the eight class-level pathways of Fig. 5(b) (Appendix B).

Grey boxes contain the Pauli operators (mirror pairs) through which the signal first enters each encoding class.
Display criterion: for every class-level pathway, the refined contributions (one per sequence of entry operators,
mirror pairs combined, resolved down to 1e-5 |c|) with |C| >= 3% |c_{3,-3}| are shown; if none reaches 3%, the largest
one is shown. In each target box, "other (n)" gives the number n of omitted refined contributions and their summed
signed value, so that every target box adds up to its class-level pathway weight. In intermediate boxes, "other (n)"
counts the entry operators (mirror groups) that occur only in omitted contributions.
Writes figures/fig_ds3_operator_refinement.pdf.

Usage: python plotting/figS1_refinement.py [--unrounded]   (--unrounded: from results/dataset_III_unrounded.json, as in
the paper; with the rounded couplings the two largest pieces of the ZZ-ZZ-YY-YY -> x^2y^3 pathway, 2.64% and 2.62%,
swap order, so a different operator is displayed in that box. Mirror pairs are labelled by a deterministic
representative, which can differ from the paper figure without changing the set of operators.)"""
import re

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from _common import FIGURES, plotstyle, results

import matplotlib.pyplot as plt  # noqa: E402

plotstyle.setup()
plt.rcParams.update({"font.size": 7})
CUT, SHARE, ALIGN = 0.03, 1, False
REF = results("dataset_III")["refinement"]
FS, FSL = 6.3, 6.1


def optex(lab):
    first = lab.split('/')[0]; sym = '/' not in lab
    toks = sorted(((int(s), l) for l, s in re.findall(r'([XYZ])(-?\d)', first)), key=lambda t: t[0])
    out = ''
    for s, l in toks:
        out += f'{l}_{{{s}}}' if (sym or s in (0, 3)) else f'{l}_{{{chr(92)}{"pm" if s > 0 else "mp"}{abs(s)}}}'
    return '$' + out + '$'
def pct(v): return f'{100*v:+.1f}%'.replace('-', '−')

paths = []                                   # one entry per class-level pathway (Fig. 5 order)
for p in REF:
    CG = p["value"]
    shown = [x for x in p["pieces"] if abs(x["value"]) >= CUT and not any(e.startswith("<rest") for e in x["entries"])]
    shown.sort(key=lambda x: -abs(x["value"]))
    real = [x for x in p["pieces"] if not any(e.startswith("<rest") for e in x["entries"])]
    if not shown:                                # keep every pathway traceable: show at least its largest piece
        shown = [max(real, key=lambda x: abs(x["value"]))]
    omitted = {}                                 # depth -> number of entry operators (mirror groups) not displayed
    for k in range(2, len(p["classes"]) - 1):
        allk = {x["entries"][k] for x in real}
        shk = {x["entries"][k] for x in shown}
        omitted[k] = len(allk - shk)
    paths.append(dict(classes=p["classes"], gens=p["gens"], C=CG, shown=shown, rest=CG - sum(x["value"] for x in shown),
                      nomit=len(real) - len(shown), omitted=omitted))

DX = [0, 60, 132, 214, 318]; XV = 432
ROW, GAPB = 7.4, 12.0
GAPG = 9.5                                          # tree mode: extra space between target boxes

def draw(groups, fname):
    """groups: list of lists of class-pathway indices drawn as one tree each (blocks: [[0],[1],...]; tree: [[0..5]])."""
    # ------------- build node lists and row positions
    trees = []
    for grp in groups:
        leaves = []                          # (key, value, path index); key = tuple of (op, gen-prefix) up to target
        for gi in grp:
            P = paths[gi]
            for x in P['shown']:
                leaves.append(dict(ops=x['entries'], gi=gi, v=x['value']))
            leaves.append(dict(ops=None, gi=gi, v=P['rest']))       # remainder row
        trees.append((grp, leaves))
    nrows = sum(len(l) for _, l in trees)
    H = nrows * ROW + (len(trees) - 1) * GAPB + 46 + (GAPG * 5 if len(trees) == 1 else 0)
    fig = plt.figure(figsize=(7.0, H / 72)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-8, 496); ax.set_ylim(-H, 0); ax.axis('off')
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    def width(s, fs):
        t = ax.text(0, 0, s, fontsize=fs); e = inv.transform(t.get_window_extent(rend)); t.remove(); return e[1, 0] - e[0, 0]
    ytop = -22.0
    for grp, leaves in trees:
        # rows: target boxes in ORDER; inside, leaves ordered so that parents stay together (sort by parent chain order)
        nodes = {}                            # node key -> dict(depth, col, label, cls key, ys)
        sh = SHARE if len(grp) > 1 else 99
        def nkey(gi, ops, k):                 # refined node identity: operator prefix + generator prefix (+ pathway if unshared)
            return (tuple(ops[:k + 1]), tuple(paths[gi]['gens'][:k])) + ((gi,) if k > sh else ())
        def ckey(gi, k):
            return (tuple(paths[gi]['classes'][:k + 1]), tuple(paths[gi]['gens'][:k])) + ((gi,) if k > sh else ())
        # order: first by class leaf (gi order in grp), then by the first-seen order of ancestors (DFS-like)
        rank = {}
        def anc_rank(L):
            return tuple(rank.setdefault(nkey(L['gi'], L['ops'], k), len(rank)) for k in range(len(L['ops']) - 1))
        ordered = []
        for gi in grp:
            Ls = [L for L in leaves if L['gi'] == gi and L['ops'] is not None]
            Ls.sort(key=lambda L: (anc_rank(L), -abs(L['v'])))
            ordered += Ls + [L for L in leaves if L['gi'] == gi and L['ops'] is None]
        y = ytop
        rows = []
        prev = None
        for L in ordered:
            if prev is not None and L['gi'] != prev: y -= GAPG
            rows.append((y, L)); y -= ROW; prev = L['gi']
        ybottom = y
        # nodes with mean-y of descendant leaves
        for yy, L in rows:
            if L['ops'] is None: continue
            P = paths[L['gi']]; m = len(P['classes']) - 1
            for k in range(m + 1):
                key = nkey(L['gi'], L['ops'], k) if k < m else nkey(L['gi'], L['ops'], k) + (L['gi'],)
                n = nodes.setdefault(key, dict(k=k, col=(k if (k < m or not ALIGN) else 4), lab=L['ops'][k], ck=ckey(L['gi'], k) + ((L['gi'],) if k == m else ()),
                                               ys=[], w=0.0, leafv=None, gi=L['gi']))
                n['ys'].append(yy); n['w'] += abs(L['v'])
                if k == m: n['leafv'] = L['v']
        for n in nodes.values(): n['y'] = float(np.mean(n['ys']))
        # resolve overlaps within each class box (keep order, enforce spacing ROW)
        boxes = {}
        for key, n in nodes.items(): boxes.setdefault(n['ck'], []).append(key)
        for ck, keys in boxes.items():
            keys.sort(key=lambda kk: -nodes[kk]['y'])
            for a, b in zip(keys[:-1], keys[1:]):
                if nodes[a]['y'] - nodes[b]['y'] < ROW: nodes[b]['y'] = nodes[a]['y'] - ROW
        # extents
        for key, n in nodes.items():
            n['x0'] = DX[n['col']]; n['x1'] = n['x0'] + width(optex(n['lab']), FS)
        # class boxes
        boxext = {}
        for ck, keys in boxes.items():
            ns = [nodes[kk] for kk in keys]; col = ns[0]['col']
            ys = [n['y'] for n in ns]; x1 = max(n['x1'] for n in ns)
            gi = ns[0]['gi']; yr = [yy for yy, L in rows if L['ops'] is None and L['gi'] == gi][0]
            if ns[0]['leafv'] is not None:                         # target box: include the remainder row
                ys.append(yr); x1 = max(x1, DX[col] + 50)
            elif ns[0]['k'] >= 2 and paths[gi]['omitted'].get(ns[0]['k'], 0) > 0:
                ys.append(yr); x1 = max(x1, DX[col] + 34)
                ax.text(DX[col], yr, f'other ({paths[gi]["omitted"][ns[0]["k"]]})', ha='left', va='center', fontsize=FSL,
                        style='italic', color='0.25', zorder=4)
            lo, hi = min(ys) - 4.0, max(ys) + 4.0
            boxext[ck] = (DX[col] - 3, x1 + 3, lo, hi)
            root = ns[0]['k'] == 0
            single = ns[0]['k'] <= 1          # Y_0 and X_0Z_{+-1}/Z_0X_{+-1}: operator nodes in Fig. 3(b), not coarse grained
            ax.add_patch(FancyBboxPatch((DX[col] - 3, lo), x1 - DX[col] + 6, hi - lo, boxstyle='round,pad=0,rounding_size=2.5',
                                        fc='white' if single else '0.95', ec='k' if single else '0.35',
                                        lw=1.2 if root else (0.6 if single else 0.5), zorder=1))
            if not single:
                cls = ck[0][-1]; lab = f'${cls}$' + (f'  ({pct(paths[ck[-1]]["C"])})' if ns[0]['leafv'] is not None else '')
                ax.text(DX[col] - 2, hi + 0.6, lab, ha='left', va='bottom', fontsize=FSL, color='0.2', zorder=3)
        for key, n in nodes.items():
            ax.text(n['x0'], n['y'], optex(n['lab']), ha='left', va='center', fontsize=FS, zorder=4)
        # edges, one generator label per class-level edge (on its heaviest arrow)
        cedges = {}
        for key, n in nodes.items():
            if n['k'] == 0: continue
            pk = key[0][:-1]; pg = key[1][:-1]
            parent = next(pp for kk, pp in nodes.items() if kk[0] == pk and kk[1] == pg and pp['k'] == n['k'] - 1
                          and (len(kk) == 2 or kk[2] == n['gi']))
            xa, ya, xc, yc = parent['x1'] + 1.5, parent['y'], n['x0'] - 1.5, n['y']
            ax.add_patch(FancyArrowPatch((xa, ya), (xc, yc), arrowstyle='-|>,head_length=0.4,head_width=0.2', mutation_scale=5,
                                         lw=0.45, color='k', shrinkA=0, shrinkB=0, zorder=2))
            ce = (parent['ck'], n['ck']); g = paths[n['gi']]['gens'][n['k'] - 1]
            c = cedges.setdefault(ce, dict(g=g, best=None))
            if c['best'] is None or n['w'] > c['best'][0]: c['best'] = (n['w'], xa, ya, xc, yc)
        for ce, c in cedges.items():
            _, xa, ya, xc, yc = c['best']; f = 0.5 if abs(yc - ya) < 1e-6 else (0.42 if abs(yc - ya) < 60 else 0.78)   # long steep edges: label near the target box
            ax.text(xa + f * (xc - xa), ya + f * (yc - ya), f'${c["g"]}$', ha='center', va='center', fontsize=FS, zorder=5,
                    bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'))
        # values
        for yy, L in rows:
            if L['ops'] is None:
                tc = DX[4] if ALIGN else DX[len(paths[L['gi']]['classes']) - 1]
                ax.text(tc, yy, f'other ({paths[L["gi"]]["nomit"]})', ha='left', va='center', fontsize=FSL, style='italic', color='0.25', zorder=4)
                xs = tc + 36; col = '0.25'
            else:
                n = nodes[nkey(L['gi'], L['ops'], len(L['ops']) - 1) + (L['gi'],)]; yy = n['y']; xs = n['x1'] + 2; col = 'k'
            ax.plot([xs, XV - 26], [yy, yy], color='0.6', lw=0.3, ls=(0, (1, 1.5)), zorder=0)
            ax.text(XV, yy, pct(L['v']), ha='right', va='center', fontsize=FS, color=col)
        ytop = ybottom - GAPB
    yt = ybottom + ROW - 6.5; tot = sum(P['C'] for P in paths)
    ax.plot([XV - 30, XV], [yt + 3.2] * 2, color='k', lw=0.5)
    ax.text(XV, yt - 2.5, f'total {100*tot:+.0f}%'.replace('-', '\u2212'), ha='right', va='center', fontsize=FS)
    plotstyle.save(fig, FIGURES / fname)


draw([list(range(len(paths)))], "fig_ds3_operator_refinement.pdf")
