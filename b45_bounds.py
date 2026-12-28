"""Evaluator-only tests of motion, indistinguishability and sufficient recovery conditions."""
import numpy as np
from numpy.polynomial import Polynomial
from b45_grid import THRESH, P, PAIRS, GRID


def extrema(poly):
    roots = poly.deriv().roots()
    z = roots.real[(abs(roots.imag)<1.e-8)&(roots.real>0)&(roots.real<1)]
    v = poly(np.r_[0.,1.,z])
    return [float(v.min()),float(v.max())]


def envelope():
    """Worst bounds on the entire allowed parameter box, with double-precision root checks."""
    t = Polynomial([0.,1.])
    g = 16*t**2*(1-t)**2
    f = t**3*(10-15*t+6*t*t)
    cubic = t**2*(3-2*t)
    # Smallest lateral separation for fixed u occurs at the largest cubic mixture.
    d2 = (.275*(1-2*(.45*f+.55*cubic)))**2+(.125*g)**2
    gy = .0645*g.deriv()/.35
    vx = .305*f.deriv()/.35
    speed = np.hypot(extrema(vx)[1],.64+extrema(gy)[1])
    acc = []
    for profile in (f,.45*f+.55*cubic):
        a2 = ((.305*profile.deriv(2))**2+(.0645*g.deriv(2))**2)/.35**4
        acc.append(np.sqrt(extrema(a2)[1]))
    feint = .305*.46/2*g.deriv()/.35
    assert extrema(feint)[1] < extrema(vx)[1]
    acc.append(extrema(feint.deriv())[1]/.35)
    bounds = dict(min_distance=min(.275*.54,np.sqrt(extrema(d2)[0])),
                  min_forward=.60-extrema(gy)[1],max_speed=speed,max_acceleration=max(acc),
                  gap_between_events=.28/.64-.365,
                  minimum_edge_clearance=.7-.275-.14/.60-.365/2)
    assert bounds['min_distance']>.12 and bounds['min_forward']>0
    assert speed<2.6 and max(acc)<21 and bounds['gap_between_events']>.046
    assert bounds['minimum_edge_clearance']>0
    return {k:float(v) for k,v in bounds.items()}


def data_bounds(f):
    """Actual bytes for each counterfactual sensor draw. No labels enter policies."""
    stages = f['stage'][:,10:].reshape(-1,2,13)
    rows = f['select']
    pixels = f['frames']
    different = np.zeros_like(stages,dtype=bool)
    for i,(single,stage) in enumerate(zip(rows,stages)):
        a = single[0,10:].reshape(2,13)
        b = single[3,10:].reshape(2,13)
        different[i] = (pixels[a]!=pixels[b]).any((-3,-2,-1))
        # Each tick has at most one binary bit. Check the actual representation for all histories.
        for m,idx in enumerate(single):
            bit = (m>>stage.clip(0))&1
            np.testing.assert_array_equal(np.where(bit,b,a),idx[10:].reshape(2,13))
            np.testing.assert_array_equal(idx[:10],single[0,:10])
    assert not (different&(stages<0)).any()
    # Number of distinct exit permutations that can be correct among four equally likely rows.
    def count(signals):
        return 2**sum((signals[:,:,PAIRS]==k).any(-1).astype('i1') for k in (0,1))
    support = count(stages)
    unique = count(np.where(different,stages,-1))
    assert np.all(unique<=support)
    a = f['motion']
    radius = f['width'][:,10:].reshape(-1,2,13)/2
    delta = abs(GRID[PAIRS][None,None]-a[:,None,None,6:8])
    central = ((delta+radius[:,:,PAIRS])<=a[:,None,None,8:9]/4).all(-1)
    r = f['restored']
    exact = f['exact']
    residual = np.max(abs(r[:,None]-exact[:,P]),(2,3)).min(1)
    near = (residual[rows[:,:,10:]].reshape(-1,4,2,13)<THRESH/2)
    cert = central[:,None]&near[:,:,:,PAIRS].all(-1)
    return dict(support=support,unique=unique,central=central,cert=cert,different=different)


def integrated_cap():
    """Exact phase integral for the independent-clock upper bound, using worst-case support.

    Maximize over feasible v via breakpoints of the piecewise-affine integral in h=.14/v.
    Every shutter gets the largest duration and exposure width. No image decoding assumed.
    """
    radius = (.365+.046)/2
    phase = .23
    # For q in [-phase,phase], left window hit iff |q-(t-.7+h)| < radius.
    values = []
    for ticks in GRID[PAIRS]:
        offsets = ticks-.7
        const = np.r_[-phase,phase,np.tile((offsets[:,None]+np.array([-radius,radius])).ravel(),2)]
        slopes = np.repeat([0,1,-1],[2,4,4])
        lo,hi = .14/.64,.14/.60
        i,j = np.where(slopes[:,None]>slopes[None,:])
        breaks = (const[j]-const[i])/(slopes[i]-slopes[j])
        shifts = np.unique(np.r_[lo,hi,breaks[(breaks>=lo)&(breaks<=hi)]])
        upper = 0.
        for h in shifts:
            ends = np.sort((const+slopes*h).clip(-phase,phase))
            mid = (ends[:-1]+ends[1:])/2
            hit = abs(offsets[None,None,:]-mid[:,None,None]+np.array([h,-h])[None,:,None])<radius
            integrand = 2.**(hit.any(2).sum(1)-2)
            upper = max(upper,float(np.diff(ends)@integrand/(2*phase)))
        values.append(upper)
    return np.array(values)
