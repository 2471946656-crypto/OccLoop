"""Separate strict geometry from the B45.12 numerical contact convention.

The published filter is deliberately conservative. Replay the direct primal
test first. For every track failing the joint test without an earlier pair
exclusion, solve its disk distances with 65 decimal digits. Neither saved
trajectory cuts nor identity labels participate in this step.
"""
from decimal import Decimal as D, localcontext
from itertools import combinations
import numpy as np
from b4512_verify import primal

E = D('.020')
V = D('.16')
ZERO = D(0)
SLACK = D('1e-50')  # Only for testing circle incidence in 65-digit arithmetic.


def sub(a, b):
    return a[0]-b[0], a[1]-b[1]


def shift(a, u, s):
    return a[0]+s*u[0], a[1]+s*u[1]


def norm(x):
    return (x[0]**2+x[1]**2).sqrt()


def inside(p, region):
    return all(norm(sub(p, a)) <= r+SLACK for a, r in region)


def vertices(first, second):
    a, r = first
    b, s = second
    v = sub(b, a)
    t = norm(v)
    if not t or t > r+s or t < abs(r-s):
        return []
    x = (t*t+r*r-s*s)/(2*t)
    y = max(ZERO, (r-x)*(r+x)).sqrt()
    foot = shift(a, v, x/t)
    return [shift(foot, (-v[1], v[0]), h/t) for h in (-y, y)]


def distance(left, right):
    """Minimum distance between intersections of one or two closed disks.

    A contact is witnessed by a centre or a circle crossing. For disjoint
    compact lenses, the closest points lie on smooth arcs or at vertices.
    An arc normal passes through its centre. A vertex acts as a zero-radius
    circle for generating candidates. Check actual membership on both sides.
    """
    region = left+right
    if any(inside(p, region) for p, _ in region):
        return ZERO
    for u, v in combinations(region, 2):
        if any(inside(p, region) for p in vertices(u, v)):
            return ZERO

    def features(disks):
        if len(disks) == 1:
            return disks
        return disks+[(p, ZERO) for p in vertices(*disks)]

    choices = []
    for a, r in features(left):
        for b, s in features(right):
            u = sub(b, a)
            n = norm(u)
            if not n:
                continue
            x, y = shift(a, u, r/n), shift(b, u, -s/n)
            if inside(x, left) and inside(y, right):
                choices.append(norm(sub(x, y)))
    if not choices:
        raise ArithmeticError('No verified closest points in direct contact check')
    return min(choices)


def clearance(track, times):
    """Return signed gaps and the original guard bands, both in metres.

    The first row corresponds to the joint four-frame test. The remaining
    rows concern the four triples. Inputs are binary64 observed positions.
    """
    with localcontext() as ctx:
        ctx.prec = 65
        y = [tuple(D.from_float(float(x)) for x in p) for p in track]
        t = [D.from_float(float(x)) for x in times]

        def one(i, j, k, h):
            z = [i, j, k, h]
            a, b, c = [V*(t[q]-t[p]) for p, q in zip(z, z[1:])]
            lhs = [(y[i], E+a), (y[j], E)]
            rhs = [(y[k], E)] if k == h else [(y[k], E), (y[h], E+c)]
            gap = distance(lhs, rhs)-b
            scale = 1+max(abs(x) for p in z for x in y[p])+max(a, b, c)+E
            return gap, D('1e-7')*scale

        pair = one(0, 1, 2, 3)
        if pair[0] > pair[1]:
            return [pair]
        return [pair, *(one(i, j, k, k) for i, j, k in combinations(range(4), 3))]


class Margin:
    """A callable adapter for the independent enumerator, without changing its source."""
    def __init__(self):
        self.rechecks = 0
        self.retained = []

    def __call__(self, tracks, t, v, e):
        assert v == .16 and e == .02
        flags = primal(tracks, t, v, e)
        # Compare the direct test's length allowance with the original speed
        # allowance. Fail closed on any near-tangent two-point disagreement.
        ids = np.flatnonzero(~flags[:, 1])
        if len(ids):
            subset = tracks[ids]
            plausible = np.ones(len(ids), bool)
            for i, j in combinations(range(4), 2):
                u = subset[:, i]-subset[:, j]
                plausible &= (u[:, 0]**2+u[:, 1]**2) <= ((v+1.e-10)*(t[j]-t[i])+2*e)**2
            if plausible.any():
                raise ArithmeticError('Two-point clearance in a different tolerance band')
        for i in np.flatnonzero(flags[:, 1] & ~flags[:, 3]):
            self.rechecks += 1
            values = clearance(tracks[i], t)
            if all(gap <= limit for gap, limit in values):
                assert len(values) == 5 and values[0][0] > 0
                self.retained.append(values)
                flags[i, 3] = True
        return flags
