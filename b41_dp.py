"""B40 two-window acceleration DP for two, three or four anonymous parts."""
from functools import lru_cache
from itertools import permutations

import numpy as np

from b32_bank import GRID


@lru_cache(maxsize=3)
def _tables(n):
    if n not in (2, 3, 4):
        raise ValueError("expected 2, 3 or 4 parts")
    order = list(permutations(range(n)))
    rank = {p: i for i, p in enumerate(order)}
    perm = np.array(order)
    inverse = perm.argsort(axis=1)
    inv = np.array([rank[tuple(p)] for p in inverse])
    # rel[s,t] maps positions in assignment s to their positions in t.
    rel = np.array([[rank[tuple(p[q])] for p in perm] for q in inverse])
    return perm, inv, rel


def two(z, a, b, i, j):
    """Return [batch, n!] minimum costs in lexicographic exit-to-entry order.

    z holds the exterior frames in lateral order. a and b contain unordered
    centers at ticks i and j. Each frame has shape [batch, n, 2].
    """
    if not 0 <= i < j < len(GRID):
        raise ValueError("invalid observation ticks")
    if (z.ndim != 4 or z.shape[1] < 7 or z.shape[-1] != 2
            or a.shape != z[:, 0].shape or b.shape != a.shape):
        raise ValueError("inconsistent exterior or observation shapes")
    perm, inv, rel = _tables(z.shape[2])
    # Bound the two n! by n! velocity-change tables for large batches.
    if len(z) > 256:
        return np.concatenate([two(z[k:k+256], a[k:k+256], b[k:k+256], i, j)
                               for k in range(0, len(z), 256)])
    start, x, y, end = [z[:, idx] for idx in (3, 4, 5, 6)]
    l, m, r = GRID[i] + .2, GRID[j] - GRID[i], 1.2 - GRID[j]

    def penalty(v, w, factor):
        return ((v - w)**2).sum((-1, -2)) * factor

    c0 = penalty((a[:, perm] - x[:, None]) / l, 10*(x - start)[:, None], 2/(.1+l))
    # Both neighboring slopes are expressed in the central frame's order.
    prev = (a[:, None] - x[:, perm]) / l
    nxt = (b[:, perm] - a[:, None]) / m
    c1 = penalty(prev[:, :, None], nxt[:, None], 2/(l+m))
    prev = (b[:, None] - a[:, perm]) / m
    nxt = (y[:, perm] - b[:, None]) / r
    c2 = penalty(prev[:, :, None], nxt[:, None], 2/(m+r))
    c3 = penalty((y[:, None] - b[:, perm]) / r, 10*(end - y)[:, None], 2/(r+.1))

    # Sum over acceleration sites, minimize over both interior assignments.
    partial = c0[:, :, None] + c1[:, inv[:, None], rel]
    best = np.full((len(z), len(perm)), np.inf)
    for t in range(len(perm)):
        score = (partial[:, :, t, None] + c2[:, rel[t, :, None], rel[t]]).min(1)
        best = np.minimum(best, score + c3[:, rel[:, t]])
    return best[:, inv]
