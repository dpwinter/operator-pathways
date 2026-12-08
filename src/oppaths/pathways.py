r"""Exact first-entry / backward-loop-erased operator pathways (Sec. II D and Appendix B of the paper).

Three levels are implemented:

* :func:`first_entry` -- exact decomposition of c_alpha by the first transition into the target set R_alpha,
  Eq. (13): c = sum_{P in R} a_P(0) lambda_P(0) + sum_{P in R, Q notin R, j} int lambda_P A^{(j)}_{PQ} a_Q^{V\R} dt.
* :func:`operator_pathways` -- recursive first-entry search with individual Pauli strings as nodes, Eq. (16).
* :func:`class_pathways` -- the same recursion with encoding classes as nodes (class blocks G_k, Appendix B E),
  together with :func:`refine_class_pathway` (operator-entry refinement) and :func:`joint_first_entry_final_class`.

All searches expand pathway suffixes in order of decreasing |net contribution|. The net value of a suffix is the exact
sum over all of its completions, so pruned branches (|net| < tau |c|) are accounted for exactly: the signed sum of
complete + pruned + unexpanded contributions equals c up to time-discretization errors ("closure").
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from .costate import TimeGrid, costate, propagate
from .pauli import restricted


def _total(families: dict) -> sp.csr_matrix:
    return sum(families.values()).tocsr()


# ============================================================================================= first entry
@dataclass
class FirstEntry:
    c: float
    zero_transition: float
    gen: np.ndarray        # generator label per entry edge
    P: np.ndarray          # entered target operator
    Q: np.ndarray          # preceding operator (outside R)
    value: np.ndarray      # int lambda_P A^{(j)}_{PQ} a_Q^{V\R} dt

    @property
    def total(self) -> float:
        return self.zero_transition + float(self.value.sum())

    def by(self, key) -> dict:
        """Aggregate entry contributions with ``key(gen, P, Q)`` -> group; values relative to c."""
        out = {}
        for g, P, Q, v in zip(self.gen, self.P, self.Q, self.value):
            k = key(str(g), int(P), int(Q))
            out[k] = out.get(k, 0.0) + float(v) / self.c
        return out

    def by_generator(self) -> dict:
        return self.by(lambda g, P, Q: g)

    def abs_sum(self) -> float:
        return float(np.abs(self.value).sum() / abs(self.c))


def first_entry(families: dict, a0, w, T: float, nt: int = 401, entry_amplitude=None) -> FirstEntry:
    """Exact first-entry decomposition. ``entry_amplitude`` optionally replaces a^{V\\R}(t) (diagnostics)."""
    grid = TimeGrid(T, nt)
    A = _total(families)
    R = w != 0
    S = ~R
    lam = costate(A, w, grid)
    aS = propagate(restricted(A, S), a0 * S, grid) if entry_amplitude is None else entry_amplitude
    c = float(w @ expm_multiply(T * A, a0))
    gens, Ps, Qs, vals = [], [], [], []
    for j, Aj in families.items():
        B = Aj.multiply(R[:, None]).multiply(S[None, :]).tocoo()
        if B.nnz == 0:
            continue
        v = B.data * (grid.w @ (lam[:, B.row] * aS[:, B.col]))
        gens += [j] * len(v)
        Ps.append(B.row), Qs.append(B.col), vals.append(v)
    zero = float(np.sum(a0[R] * lam[0, R]))
    cat = (lambda x: np.concatenate(x)) if vals else (lambda x: np.zeros(0))
    return FirstEntry(c, zero, np.array(gens), cat(Ps), cat(Qs), cat(vals))


# ============================================================================================= operator level
@dataclass
class SearchResult:
    c: float
    complete: list               # dicts with 'seq' (operator indices or class ids, Heisenberg order) and 'value'
    pruned: list = field(default_factory=list)
    pruned_seqs: list = field(default_factory=list)
    unexpanded: list = field(default_factory=list)
    expanded: int = 0
    bookkeeping_max: float = 0.0
    total_entry: float = 0.0

    @property
    def resolved(self) -> float:
        return sum(x["value"] for x in self.complete) / self.c

    @property
    def closure(self) -> float:
        return (sum(x["value"] for x in self.complete) + sum(self.pruned) + sum(self.unexpanded)) / self.c

    def abs_omitted_lower_bound(self, shown: list) -> float:
        """Lower bound on sum |omitted| / |c|: complete pathways not in ``shown`` plus |net| of pruned branches."""
        ids = {id(x) for x in shown}
        return (sum(abs(x["value"]) for x in self.complete if id(x) not in ids) + sum(map(abs, self.pruned))
                + sum(map(abs, self.unexpanded))) / abs(self.c)

    def summary(self) -> dict:
        return dict(c=self.c, n_complete=len(self.complete), resolved=self.resolved, closure=self.closure,
                    pruned_signed=sum(self.pruned) / self.c, pruned_abs=sum(map(abs, self.pruned)) / abs(self.c),
                    unexpanded_signed=sum(self.unexpanded) / self.c, expanded=self.expanded,
                    bookkeeping_max=self.bookkeeping_max)


def _corr(nu: np.ndarray, g: np.ndarray, dt: float) -> np.ndarray:
    """K(u_i) = int_{u_i}^T nu(s) g(s - u_i) ds (trapezoid)."""
    nt = len(nu)
    K = np.zeros(nt)
    for i in range(nt - 1):
        f = nu[i:] * g[: nt - i]
        K[i] = dt * (f.sum() - 0.5 * (f[0] + f[-1]))
    return K


def operator_pathways(families: dict, a0, w, T: float, tau: float = 0.005, nt: int = 401,
                      max_nodes: int = 4000, verbose: bool = False) -> SearchResult:
    r"""Exact operator-level pathway search (individual Pauli strings as nodes).

    A suffix sigma = (Q -> ... -> P_m) carries a kernel nu(s); its net value is int nu(s) a_Q^S(s) ds with
    S = V \ (R u {later pathway operators}). Splitting a_Q^S by its first entry into Q,
        a_Q^S(s) = g(s) a_Q(0) + int_0^s g(s-u) sum_{Q'} A_{QQ'} a_{Q'}^{S\{Q}}(u) du,    g = [e^{tA_S}]_{QQ},
    gives the terminated pathway a_Q(0) int nu g and children with nu'(u) = A_{QQ'} int_u^T nu(s) g(s-u) ds.
    Transitions use the total generator; :func:`generator_split` resolves a pathway over generator labels exactly.
    """
    grid = TimeGrid(T, nt)
    A = _total(families)
    R = w != 0
    S0 = ~R
    lam = costate(A, w, grid)
    c = float(w @ expm_multiply(T * A, a0))
    aS0 = propagate(restricted(A, S0), a0 * S0, grid)
    B = A.multiply(R[:, None]).multiply(S0[None, :]).tocoo()
    heap, cnt, res = [], 0, SearchResult(c=c, complete=[])
    zero = float(np.sum(a0[R] * lam[0, R]))
    for P in np.flatnonzero(R & (a0 != 0)):
        res.complete.append(dict(seq=[int(P)], value=float(a0[P] * lam[0, P])))
    for P, Q, v in zip(B.row, B.col, B.data):
        if not np.any(aS0[:, Q]):
            continue
        nu = lam[:, P] * v
        net = grid.integrate(nu * aS0[:, Q])
        res.total_entry += net
        node = dict(seq=[int(Q), int(P)], nu=nu, mask=S0, net=net)
        if abs(net) >= tau * abs(c):
            heapq.heappush(heap, (-abs(net), cnt, node)); cnt += 1
        else:
            res.pruned.append(net); res.pruned_seqs.append(node["seq"])
    res.total_entry += zero
    book = []
    while heap and res.expanded < max_nodes:
        _, _, nd = heapq.heappop(heap)
        res.expanded += 1
        Q, mask = nd["seq"][0], nd["mask"]
        AS = restricted(A, mask)
        eQ = np.zeros(len(mask)); eQ[Q] = 1.0
        g = propagate(AS, eQ, grid)[:, Q]
        term = a0[Q] * grid.integrate(nd["nu"] * g)
        if term != 0.0:
            res.complete.append(dict(seq=nd["seq"], value=float(term)))
        mask2 = mask.copy(); mask2[Q] = False
        aS2 = propagate(restricted(A, mask2), a0 * mask2, grid)
        K = _corr(nd["nu"], g, grid.dt)
        row = A.getrow(Q).tocoo()
        child_sum = 0.0
        for Qp, v in zip(row.col, row.data):
            if not mask2[Qp] or not np.any(aS2[:, Qp]):
                continue
            nu2 = v * K
            net2 = grid.integrate(nu2 * aS2[:, Qp])
            child_sum += net2
            child = dict(seq=[int(Qp)] + nd["seq"], nu=nu2, mask=mask2, net=net2)
            if abs(net2) >= tau * abs(c):
                heapq.heappush(heap, (-abs(net2), cnt, child)); cnt += 1
            else:
                res.pruned.append(net2); res.pruned_seqs.append(child["seq"])
        book.append(nd["net"] - term - child_sum)
        if verbose and res.expanded % 200 == 0:
            print(f"  expanded {res.expanded}, heap {len(heap)}, resolved {res.resolved:+.3f}", flush=True)
    res.unexpanded = [nd["net"] for _, _, nd in heap]
    res.bookkeeping_max = float(np.max(np.abs(book)) / abs(c)) if book else 0.0
    return res


def generator_split(seq, families: dict) -> dict:
    """Exact split of an operator pathway over generator labels, using multilinearity in the transition elements:
    C(gamma; j_1..j_m) = C(gamma) prod_k A^{(j_k)}_{P_k P_{k-1}} / A_{P_k P_{k-1}}. Returns {(j_1,..,j_m): fraction}."""
    out = {(): 1.0}
    for a, b in zip(seq[:-1], seq[1:]):
        parts = {j: Aj[b, a] for j, Aj in families.items() if Aj[b, a] != 0}
        tot = sum(parts.values())
        out = {lab + (j,): f * e / tot for lab, f in out.items() for j, e in parts.items()}
    return out


def resolve_generators(res: SearchResult, families: dict) -> list:
    """Generator-resolved pathways ``[{'seq', 'gens', 'value'}]`` (values relative to c)."""
    out = []
    for x in res.complete:
        for gens, f in generator_split(x["seq"], families).items():
            out.append(dict(seq=list(x["seq"]), gens=list(gens), value=f * x["value"] / res.c))
    return out


def combine_mirror(paths: list, basis) -> list:
    """Sum generator-resolved pathways related by reflection about the readout site (the '+-1' notation)."""
    groups = {}
    for p in paths:
        seq = tuple(p["seq"]); ms = tuple(basis.mirror(i) for i in seq)
        key = (max(seq, ms), tuple(p["gens"]))
        g = groups.setdefault(key, dict(seq=list(key[0]), gens=list(key[1]), value=0.0, members=[]))
        g["value"] += p["value"]
        g["members"].append(dict(seq=list(seq), value=p["value"]))
    return sorted(groups.values(), key=lambda g: -abs(g["value"]))


# ============================================================================================= class level
def _backward_z(AS_T: sp.csr_matrix, src: np.ndarray, grid: TimeGrid) -> np.ndarray:
    """z(u_i) for -z' = A_S^T z + src(u), z(T) = 0 (trapezoid in the source, exact propagation)."""
    z = np.zeros_like(src)
    dt = grid.dt
    for i in range(grid.nt - 2, -1, -1):
        z[i] = expm_multiply(AS_T * dt, z[i + 1] + 0.5 * dt * src[i + 1]) + 0.5 * dt * src[i]
    return z


def _forward(AS: sp.csr_matrix, src: np.ndarray, grid: TimeGrid, g0=None) -> np.ndarray:
    """g(t_i) for g' = A_S g + src(t), g(0) = g0 (trapezoid in the source, exact propagation)."""
    g = np.zeros_like(src)
    if g0 is not None:
        g[0] = g0
    dt = grid.dt
    for i in range(grid.nt - 1):
        g[i + 1] = expm_multiply(AS * dt, g[i] + 0.5 * dt * src[i]) + 0.5 * dt * src[i + 1]
    return g


def class_pathways(families: dict, a0, w, class_id: np.ndarray, T: float, tau: float = 0.005, nt: int = 201,
                   max_nodes: int = 3000, verbose: bool = False) -> SearchResult:
    r"""Exact class-level pathway search (Appendix B E).

    A suffix node (K, S, nu) contributes int nu(s)^T a_K^S(s) ds. With z(u) = int_u^T e^{(s-u)A_S^T} Pi_K nu(s) ds and
    w = Pi_K z, the terminated pathway is a_K(0)^T w(0) and the children have nu'(u) = (A^{(j)}_{K K'})^T w(u).
    ``class_id`` assigns every Pauli string to a node (encoding class or any other partition with R a union of nodes).
    Complete pathways carry 'seq' (node ids) and 'gens' (generator labels), both in Heisenberg order."""
    grid = TimeGrid(T, nt)
    AJ = {j: sp.csr_matrix(Aj) for j, Aj in families.items()}
    A = _total(AJ)
    R = w != 0
    S0 = ~R
    lam = costate(A, w, grid)
    c = float(w @ expm_multiply(T * A, a0))
    aS0 = propagate(restricted(A, S0), a0 * S0, grid)
    heap, cnt, res = [], 0, SearchResult(c=c, complete=[])
    for j, Aj in AJ.items():
        B = Aj.multiply(R[:, None]).multiply(S0[None, :]).tocsr()
        for Kt in np.unique(class_id[R]):
            Bt = B.multiply(((class_id == Kt) & R)[:, None]).tocsr()
            nu_full = (Bt.T @ lam.T).T
            act = np.flatnonzero(np.abs(nu_full).sum(0) > 0)
            for K in np.unique(class_id[act]):
                idx = np.flatnonzero((class_id == K) & S0)
                nu = nu_full[:, idx]
                net = grid.integrate(np.einsum("ti,ti->t", nu, aS0[:, idx]))
                res.total_entry += net
                node = dict(seq=[int(K), int(Kt)], gens=[j], idx=idx, nu=nu, mask=S0, net=net)
                if abs(net) >= tau * abs(c):
                    heapq.heappush(heap, (-abs(net), cnt, node)); cnt += 1
                else:
                    res.pruned.append(net)
    book = []
    while heap and res.expanded < max_nodes:
        _, _, nd = heapq.heappop(heap)
        res.expanded += 1
        K, mask = nd["seq"][0], nd["mask"]
        mk = (class_id == K) & mask
        AS = restricted(A, mask)
        src = np.zeros((grid.nt, len(mask)))
        src[:, nd["idx"]] = nd["nu"]
        wk = _backward_z(AS.T.tocsr(), src, grid) * mk
        term = float(a0 @ wk[0])
        if term != 0.0:
            res.complete.append(dict(seq=nd["seq"], gens=nd["gens"], value=term))
        mask2 = mask & ~mk
        aS2 = propagate(restricted(A, mask2), a0 * mask2, grid)
        child_sum = 0.0
        for j, Aj in AJ.items():
            Bj = Aj.multiply(mk[:, None]).multiply(mask2[None, :]).tocsr()
            nu_all = (Bj.T @ wk.T).T
            act = np.flatnonzero(np.abs(nu_all).sum(0) > 0)
            for Kp in np.unique(class_id[act]):
                idx2 = np.flatnonzero((class_id == Kp) & mask2)
                nu2 = nu_all[:, idx2]
                net2 = grid.integrate(np.einsum("ti,ti->t", nu2, aS2[:, idx2]))
                child_sum += net2
                ch = dict(seq=[int(Kp)] + nd["seq"], gens=[j] + nd["gens"], idx=idx2, nu=nu2, mask=mask2, net=net2)
                if abs(net2) >= tau * abs(c):
                    heapq.heappush(heap, (-abs(net2), cnt, ch)); cnt += 1
                else:
                    res.pruned.append(net2)
        book.append(nd["net"] - term - child_sum)
        if verbose and res.expanded % 50 == 0:
            print(f"  expanded {res.expanded}, heap {len(heap)}, resolved {res.resolved:+.3f}", flush=True)
    res.unexpanded = [nd["net"] for _, _, nd in heap]
    res.bookkeeping_max = float(np.max(np.abs(book)) / abs(c)) if book else 0.0
    return res


def _class_chain(families, a0, w, class_id, seq, gens, grid):
    """Masks, restricted generators and transition blocks of one class-level pathway (Heisenberg order)."""
    A = _total(families)
    R = w != 0
    S0 = ~R
    m = len(seq) - 1
    mk = [class_id == K for K in seq]
    masks = []
    for k in range(m):
        s = S0.copy()
        for l in range(k + 1, m):
            s &= ~mk[l]
        masks.append(s)
    AS = [restricted(A, s) for s in masks]
    Bs = []
    for k in range(m):
        rows = mk[k + 1] & (R if k == m - 1 else masks[k + 1])
        Bs.append(sp.csr_matrix(families[gens[k]]).multiply(rows[:, None]).multiply((mk[k] & masks[k])[None, :]).tocsr())
    return A, R, m, mk, masks, AS, Bs


def class_pathway_value(families: dict, a0, w, class_id, seq, gens, T: float, nt: int = 201,
                        propagators: bool = True, evolve_costate: bool = True) -> float:
    r"""Value of one class-level pathway (forward evaluation of Eq. (B11)).

    ``propagators=False`` replaces the restricted class propagators G_k by their zeroth-order value (identity on the
    class: no excursions before the first entry); ``evolve_costate=False`` replaces lambda(t) by its terminal value
    w (no evolution after the first entry). Both switches are diagnostic evaluations, not generator interventions."""
    grid = TimeGrid(T, nt)
    A, R, m, mk, masks, AS, Bs = _class_chain(families, a0, w, class_id, seq, gens, grid)
    b0 = a0 * mk[0] * masks[0]
    if propagators:
        b = propagate(AS[0], b0, grid) * mk[0]
    else:
        b = np.tile(b0, (grid.nt, 1))
    for k in range(1, m):
        src = (Bs[k - 1] @ b.T).T
        if propagators:
            b = _forward(AS[k], src, grid) * mk[k]
        else:
            b = np.cumsum(np.r_[np.zeros((1, src.shape[1])), 0.5 * grid.dt * (src[1:] + src[:-1])], axis=0)
    flux = (Bs[m - 1] @ b.T).T
    lam = costate(A, w, grid) if evolve_costate else np.tile(w, (grid.nt, 1))
    return grid.integrate(np.einsum("tp,tp->t", lam, flux))


def refine_class_pathway(families: dict, a0, w, class_id, seq, gens, T: float, group, label, nt: int = 201,
                         cut: float = 1e-5, c: float | None = None) -> list:
    """Operator-entry refinement of a class-level pathway (Appendix B E).

    Every transition block is split by the operator (group) through which the signal enters the next class:
    the value is linear in each block, so the pieces sum exactly to the class-level pathway weight while the
    restricted propagators are unchanged. ``group(i)`` maps an operator to its group key (e.g. a mirror pair) and
    ``label(members)`` gives its display label. Pieces below ``cut |c|`` are collected as '<rest@node>'.
    Returns ``[(entry labels, value / c)]``."""
    grid = TimeGrid(T, nt)
    A, R, m, mk, masks, AS, Bs = _class_chain(families, a0, w, class_id, seq, gens, grid)
    lam = costate(A, w, grid)
    if c is None:
        c = float(w @ expm_multiply(T * A, a0))
    wk = [None] * (m + 1)
    wk[m] = lam * (mk[m] & R)
    for k in range(m - 1, -1, -1):
        wk[k] = _backward_z(AS[k].T.tocsr(), (Bs[k].T @ wk[k + 1].T).T, grid) * mk[k]
    f0 = propagate(AS[0], a0 * mk[0] * masks[0], grid) * mk[0]
    out = []

    def rec(k, f, labels):
        Bc = Bs[k].tocoo()
        rowval = {}
        for r, s, v in zip(Bc.row, Bc.col, Bc.data):
            rowval[r] = rowval.get(r, 0.0) + grid.integrate(wk[k + 1][:, r] * v * f[:, s])
        groups = {}
        for r, v in rowval.items():
            g = groups.setdefault(group(r), [[], 0.0])
            g[0].append(r); g[1] += v
        rest = 0.0
        for _, (rows, v) in sorted(groups.items(), key=lambda kv: -abs(kv[1][1])):
            if v == 0.0:
                continue
            lab = label(rows)
            if k + 1 == m or abs(v) < cut * abs(c):
                if k + 1 == m and abs(v) >= cut * abs(c):
                    out.append((labels + [lab], v / c))
                else:
                    rest += v
                continue
            sel = np.zeros(A.shape[0], bool); sel[rows] = True
            src = (Bs[k].multiply(sel[:, None]).tocsr() @ f.T).T
            rec(k + 1, _forward(AS[k + 1], src, grid) * mk[k + 1], labels + [lab])
        if rest:
            out.append((labels + [f"<rest@{k + 1}>"], rest / c))

    rec(0, f0, [label([int(np.flatnonzero(a0 * mk[0])[0])])])
    return sorted(out, key=lambda x: -abs(x[1]))


def joint_first_entry_final_class(families: dict, a0, w, class_id, T: float, nt: int = 401,
                                  final_vectors: dict | None = None) -> dict:
    r"""Joint decomposition C_{K -> K'} (Appendix B E): first entry into R through class K, terminal costate
    restricted to the final class K' (lambda_{alpha,K'}(t) = e^{(T-t)A^T} Pi_{K'} w). Returns {(K, K'): value / c}.
    ``final_vectors`` optionally replaces the class-restricted projection vectors (e.g. azimuthally filtered ones)."""
    grid = TimeGrid(T, nt)
    A = _total(families)
    R = w != 0
    S0 = ~R
    aS0 = propagate(restricted(A, S0), a0 * S0, grid)
    entry = sum((Aj.multiply(R[:, None]).multiply(S0[None, :]).tocsr() @ aS0.T).T for Aj in families.values())
    c = float(w @ expm_multiply(T * A, a0))
    finals = final_vectors or {K: np.where(class_id == K, w, 0.0) for K in np.unique(class_id[R])}
    out = {}
    for Kp, wK in finals.items():
        lamK = costate(A, wK, grid)
        out[("zero-transition", Kp)] = float(np.sum(a0[R] * lamK[0, R])) / c
        for K in np.unique(class_id[R]):
            rows = (class_id == K) & R
            out[(int(K), Kp)] = grid.integrate(np.einsum("tp,tp->t", lamK[:, rows], entry[:, rows])) / c
    return out
