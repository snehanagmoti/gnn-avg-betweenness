"""
Exact reduction of average betweenness for every candidate edge, and the
affected-set clues used by the model.

Setting: connected, undirected, unweighted graph; D is the all-pairs distance matrix.

Every shortest s-t path has d(s,t) - 1 inner nodes, so the total betweenness is
the sum of (d(s,t) - 1) over all pairs.  Adding (u, v) therefore lowers it by the
total number of hops the new edge saves.

Only some pairs can save hops (Parotsidis, Pitoura & Tsaparas, SDM 2015).  The
path s -> u -> v -> t is shorter only if
    a_s = d(s,v) - d(s,u) - 1 >= 1      (s is at least 2 hops closer to u)
    b_t = d(t,u) - d(t,v) - 1 >= 1      (t is at least 2 hops closer to v)
The two groups S = {a_s >= 1} and T = {b_t >= 1} never overlap, so each
improving pair is counted once:
    gain(u,v) = sum over s in S, t in T of max(0, d(s,t) - d(s,u) - 1 - d(v,t))
A pair can never save more than min(a_s, b_t), which gives an upper bound that
only needs the two histograms of a and b.

Reduction in (normalised) average betweenness = gain * 2 / (n (n-1) (n-2)).
"""
import numpy as np


def scale_factor(n, normalize=True):
    """Hops saved -> drop in average betweenness (NetworkX normalisation)."""
    return (2.0 / ((n - 1) * (n - 2)) if normalize else 1.0) / n


def level_histograms(D, edges, L=None):
    """Per candidate edge: how many nodes save 0, 1, ..., L hops on the u side (cntA)
    and on the v side (cntB).  Level 0 is set to zero, as those nodes gain nothing."""
    u, v = edges[:, 0], edges[:, 1]
    A = D[v] - D[u] - 1          # a for every node, one row per edge
    B = -A - 2                   # b = d(x,u) - d(x,v) - 1 = -a - 2
    if L is None:
        L = int(D.max())
    cntA = np.stack([(A == i).sum(1) for i in range(L + 1)], 1)
    cntB = np.stack([(B == i).sum(1) for i in range(L + 1)], 1)
    cntA[:, 0] = 0
    cntB[:, 0] = 0
    return cntA, cntB


def pair_features(D, edges):
    """The 7 affected-set clues.  min/max keep them the same for (u, v) and (v, u)."""
    cntA, cntB = level_histograms(D, edges)
    lv = np.arange(cntA.shape[1])
    nS, nT = cntA.sum(1), cntB.sum(1)                # group sizes
    sumA, sumB = cntA @ lv, cntB @ lv                # hops saved on each side
    M = np.minimum.outer(lv, lv).astype(np.float64)
    ub = np.einsum("ei,ij,ej->e", cntA.astype(np.float64), M, cntB.astype(np.float64))
    return {
        "aff_min": np.minimum(nS, nT),
        "aff_max": np.maximum(nS, nT),
        "aff_prod": nS * nT,                         # trips that could get shorter
        "lvl_sum_min": np.minimum(sumA, sumB),
        "lvl_sum_max": np.maximum(sumA, sumB),
        "one_sided": sumA + sumB,                    # trips that end at u or v
        "ub": ub,                                    # upper bound on the gain
    }


def exact_gain(D, u, v):
    """Hops saved by adding (u, v).  Only the S x T block of D is touched."""
    a = D[:, v] - D[:, u] - 1
    S = np.nonzero(a >= 1)[0]
    T = np.nonzero(a <= -3)[0]           # b >= 1  <=>  a <= -3
    if len(S) == 0 or len(T) == 0:
        return 0.0
    new = D[S, u][:, None] + 1 + D[v, T][None, :]
    return float(np.maximum(0, D[np.ix_(S, T)] - new).sum())


def exact_gains(D, edges):
    return np.array([exact_gain(D, int(u), int(v)) for u, v in edges])


# Same computation compiled with numba and run in parallel over the edges.
try:
    import numba as _nb

    @_nb.njit(parallel=True, cache=True)
    def _gains_nb(D, eu, ev):
        n = D.shape[0]
        E = eu.shape[0]
        out = np.zeros(E)
        for e in _nb.prange(E):
            u = eu[e]
            v = ev[e]
            S = np.empty(n, np.int64)
            T = np.empty(n, np.int64)
            ns = 0
            nt = 0
            for x in range(n):                  # split the nodes into S and T
                a = D[x, v] - D[x, u] - 1
                if a >= 1:
                    S[ns] = x
                    ns += 1
                elif a <= -3:
                    T[nt] = x
                    nt += 1
            g = 0.0
            for i in range(ns):                 # add up the savings of S x T
                s = S[i]
                dsu = D[s, u] + 1
                for j in range(nt):
                    t = T[j]
                    d = D[s, t] - dsu - D[v, t]
                    if d > 0:
                        g += d
            out[e] = g
        return out

    def exact_gains_fast(D, edges):
        D = np.ascontiguousarray(D, dtype=np.int64)
        return _gains_nb(D, edges[:, 0].astype(np.int64), edges[:, 1].astype(np.int64))

except ImportError:            # without numba the plain numpy version is used
    exact_gains_fast = exact_gains
