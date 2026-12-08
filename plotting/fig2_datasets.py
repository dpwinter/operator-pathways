"""Fig. 2: input-state geometry of the three classification tasks on the Bloch sphere.

Sampling domains (identical to oppaths.features.sample_dataset):
  Dataset I  : n_z in [0.3, 0.8] (y=+1) or [-0.8, -0.3] (y=-1), uniform azimuth
  Dataset II : n_z = +-1/sqrt2, phi in [pi/4, 3pi/4] u [5pi/4, 7pi/4];  y = sgn(n_y n_z)
  Dataset III: |n_z| <= 0.6 (n_perp >= 0.8), |sin 3phi| >= 0.4;          y = sgn(sin 3phi)
Red: class y = +1, blue: class y = -1; pale colours mark the far side of the sphere.
Writes figures/fig_datasets.pdf. Requires shapely.
"""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oppaths import plotstyle  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import shapely  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from matplotlib.patches import Polygon as MPoly  # noqa: E402
from shapely.geometry import Polygon, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

plotstyle.setup()
RED, BLUE = np.array([0.62, 0.09, 0.13]), np.array([0.00, 0.37, 0.60])


def tint(c, w):
    return tuple((1 - w) * c + w * np.ones(3))      # mix with white (opaque)


BACK = 0.80                                          # white fraction for the far-side surface
EL, AZ = np.radians(float(os.environ.get("FIG_EL", 22.0))), np.radians(float(os.environ.get("FIG_AZ", -48.0)))
V = np.array([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)])   # towards the viewer
E1 = np.array([-np.sin(AZ), np.cos(AZ), 0.0])                                  # screen right
E2 = np.cross(V, E1)                                                           # screen up
PI = np.pi


def nvec(th, ph):
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)


def proj(n):
    n = np.asarray(n)
    return np.stack([n @ E1, n @ E2], -1)


# ---------------------------------------------------------------- dataset domains (theta = polar angle)
TH = lambda nz: np.arccos(nz)
s04 = np.arcsin(0.4) / 3                       # |sin 3phi| >= 0.4  <=>  phi in [k pi/3 + s04, (k+1) pi/3 - s04]
DOMAINS = {
 'I':  [(+1, (TH(0.8), TH(0.3)), (0, 2 * PI)), (-1, (TH(-0.3), TH(-0.8)), (0, 2 * PI))],
 'III': [(+int(np.sign(np.sin(3 * (k * PI / 3 + PI / 6)))), (TH(0.6), TH(-0.6)), (k * PI / 3 + s04, (k + 1) * PI / 3 - s04)) for k in range(6)],
}
# Dataset II: one-dimensional arcs (latitude circles n_z = +-1/sqrt2, restricted azimuth)
ARCS = [(+1, PI / 4, (PI / 4, 3 * PI / 4)), (-1, PI / 4, (5 * PI / 4, 7 * PI / 4)),
        (-1, 3 * PI / 4, (PI / 4, 3 * PI / 4)), (+1, 3 * PI / 4, (5 * PI / 4, 7 * PI / 4))]

# ---------------------------------------------------------------- hemisphere clipping in parameter space
def visible_poly():
    """Front hemisphere {n.V > 0} in (theta, phi'), phi' = phi - AZ in [-pi, pi]."""
    th = np.linspace(1e-6, PI - 1e-6, 2001)
    arg = -np.tan(EL) * np.cos(th) / np.sin(th)
    pm = np.arccos(np.clip(arg, -1, 1))
    k = pm > 1e-9
    pts = list(zip(th[k], pm[k])) + list(zip(th[k][::-1], -pm[k][::-1]))
    if th[k][0] > 1e-3: pts = [(0, PI), *pts, (0, -PI)]
    return Polygon(pts).buffer(0)
VIS = visible_poly(); STRIP = box(0, -PI, PI, PI)

def rect_pieces(th_rng, ph_rng):
    a, b = th_rng; p0, p1 = ph_rng[0] - AZ, ph_rng[1] - AZ
    out = []
    for s in (-2 * PI, 0, 2 * PI):
        r = box(a, p0 + s, b, p1 + s).intersection(STRIP)
        if not r.is_empty: out.append(r)
    return unary_union(out)

def to_screen(geom, eps=2e-3):
    geom = shapely.segmentize(geom, eps)
    polys = [geom] if geom.geom_type == 'Polygon' else list(getattr(geom, 'geoms', []))
    out = []
    for p in polys:
        if p.is_empty or p.geom_type != 'Polygon': continue
        c = np.array(p.exterior.coords); xy = proj(nvec(c[:, 0], c[:, 1] + AZ))
        out.append(Polygon(xy).buffer(0))
    return unary_union(out).buffer(1e-5).buffer(-1e-5)

def add_geom(ax, g, **kw):
    for p in ([g] if g.geom_type == 'Polygon' else list(getattr(g, 'geoms', []))):
        if p.is_empty: continue
        ax.add_patch(MPoly(np.array(p.exterior.coords), closed=True, **kw))
        for hole in p.interiors: ax.add_patch(MPoly(np.array(hole.coords), closed=True, fc='white', ec='none', zorder=kw.get('zorder', 1)))

def split_curve(n):
    """Return list of (xy, front) runs of a 3D curve."""
    f = n @ V > 0; runs, i = [], 0
    while i < len(n):
        j = i
        while j + 1 < len(n) and f[j + 1] == f[i]: j += 1
        runs.append((proj(n[max(i - 1, 0):j + 2]), f[i])); i = j + 1
    return runs

# ---------------------------------------------------------------- common sphere frame
def frame(ax, under):
    """under=True: elements drawn before front data (back equator, back meridian). under=False: outline, front lines, axes."""
    t = np.linspace(0, 2 * PI, 721)
    eq = nvec(np.full_like(t, PI / 2), t)
    for curve in (eq,):
        for xy, front in split_curve(curve):
            if under and not front: ax.plot(*xy.T, color='0.62', lw=0.45, ls=(0, (2.2, 1.6)), zorder=2)
            if not under and front: ax.plot(*xy.T, color='0.55', lw=0.5, zorder=6)
    if not under:
        ax.add_patch(Circle((0, 0), 1, fc='none', ec='0.25', lw=0.8, zorder=7))
        for i, lab in enumerate((r'$n_x$', r'$n_y$', r'$n_z$')):
            e = np.eye(3)[i]; tip = proj(1.5 * e); base = proj(-1.0 * e)
            ax.plot([base[0], proj(e)[0]], [base[1], proj(e)[1]], color='0.15', lw=0.55, zorder=8)
            ax.annotate('', xy=tip, xytext=proj(e), arrowprops=dict(arrowstyle='-|>', lw=0.55, color='0.15', mutation_scale=5.5, shrinkA=0, shrinkB=0), zorder=8)
            d = tip / np.linalg.norm(tip); off = 0.15 * d
            ax.text(tip[0] + off[0], tip[1] + off[1], lab, ha='center', va='center', fontsize=9, zorder=9)
    else:
        ax.add_patch(Circle((0, 0), 1, fc='white', ec='none', zorder=0))

def panel_regions(ax, ds):
    frame(ax, under=True)
    col = {+1: RED, -1: BLUE}
    if ds in DOMAINS:
        for side, z, w in (('back', 3, BACK), ('front', 5, 0.0)):
            for c in (+1, -1):
                g = unary_union([rect_pieces(r, p) for cc, r, p in DOMAINS[ds] if cc == c])
                g = g.intersection(VIS) if side == 'front' else g.difference(VIS)
                if g.is_empty: continue
                add_geom(ax, to_screen(g), fc=tint(col[c], w), ec='none', lw=0, zorder=z)
    else:
        for th0 in (PI / 4, 3 * PI / 4):           # full latitude circles n_z = +-1/sqrt2 (thin), sampled arcs (thick)
            ph = np.linspace(0, 2 * PI, 721); n = nvec(np.full_like(ph, th0), ph)
            for xy, front in split_curve(n):
                ax.plot(*xy.T, color='0.55' if front else '0.75', lw=0.45, ls=(0, (1.0, 1.4)), zorder=4 if front else 2)
        for c, th0, (p0, p1) in ARCS:
            ph = np.linspace(p0, p1, 400); n = nvec(np.full_like(ph, th0), ph)
            for xy, front in split_curve(n):
                ax.plot(*xy.T, color=tint(col[c], 0 if front else BACK), lw=2.6, solid_capstyle='butt', zorder=5 if front else 3)
    frame(ax, under=False)


def make(fname="fig_datasets.pdf"):
    FW, PW, H = 7.0, 2.05, 2.15
    fig = plt.figure(figsize=(FW, H))
    G = (FW - 3 * PW) / 4
    for i, ds in enumerate(("I", "II", "III")):
        x0 = G + i * (PW + G)
        ax = fig.add_axes([x0 / FW, 0.0, PW / FW, 1.0])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-1.35, 1.55)
        ax.set_ylim(-1.2, 1.78)
        panel_regions(ax, ds)
        fig.text((x0 - 0.05) / FW, 0.985, f"({'abc'[i]})", ha="left", va="top", fontsize=9)
    fig.savefig(ROOT / "figures" / fname)
    plt.close(fig)


if __name__ == "__main__":
    make()
