"""Post-observation exclusion for an anonymous pair with one possible bad set.

Inputs contain only observed positions, timestamps and declared bounds.
Each discarded assignment carries a checkable pair of enclosing-ball weights.
See b45/lenses/proof.md for the real-arithmetic argument.
"""
from itertools import combinations, product
import json

import numpy as np

RULES = ('adjacent', 'pairs', 'triples', 'joint')
CUTS = (3, 6, 10, 11)
HOPS = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (0, 3)]
# Each cut specifies an outer left, inner left, inner right, outer right.
# A duplicated index is the ordinary localization disk at that position.
PROBES = ([(i,i,j,j) for i,j in HOPS] +
          [(i,j,k,k) for i,j,k in combinations(range(4), 3)] + [(0,1,2,3)])
BITS = np.array([[0,*p] for p in product((0,1), repeat=3)])
ORDER = np.stack([BITS, 1-BITS], axis=-1)
SLOTS = np.arange(4)[None,:,None]


def norm(x):
    return np.hypot(x[...,0], x[...,1])


def cross(a, b):
    return a[...,0]*b[...,1] - a[...,1]*b[...,0]


def features(a, b, radius, error):
    """Two disk centers and up to two boundary vertices per row."""
    delta = b-a
    d = norm(delta)
    unit = delta/np.where(d > 0, d, 1)[:,None]
    foot = .5*(d+(radius-error)*(radius+error)/np.where(d > 0, d, 1))
    center = a+unit*foot[:,None]
    h = np.sqrt(np.maximum(0, (radius-foot)*(radius+foot)))
    dy = h[:,None]*np.stack([-unit[:,1],unit[:,0]], axis=1)
    # Extra directions from disjoint, nested or coincident circles are harmless.
    return np.stack([a,b,center+dy,center-dy], axis=1)


def enclosure(a, b, r, e, vertices, direction):
    """Bound a lens by a disk. Any weight in [0,1] is safe in exact arithmetic."""
    # The first feature axis belongs to this lens, the second to the other.
    outer, inner = a[:,None,None], b[:,None,None]
    num = cross(direction[:,2:], vertices[:,2:,None]-inner)
    den = cross(direction[:,2:], outer-inner)
    # Tangency gives a singleton. This weight makes the enclosing radius zero.
    fallback = e/np.where(r+e > 0, r+e, 1)
    ratio = np.broadcast_to(fallback[:,None,None], num.shape).copy()
    np.divide(num, den, out=ratio, where=np.abs(den)>1.e-20)
    w = np.empty(direction.shape[:-1])
    w[:,0], w[:,1], w[:,2:] = 1., 0., ratio.clip(0.,1.)
    center = inner+w[...,None]*(outer-inner)
    rad2 = (w*r[:,None,None]**2 + (1-w)*e**2
            - w*(1-w)*np.sum((outer-inner)**2, axis=-1))
    return center, np.sqrt(np.maximum(0.,rad2)), w


def separation(y, step, e, triple):
    """Return a strict separation witness if found. Preserve doubtful contacts."""
    a,b,c,d = y.transpose(1,0,2)
    left = features(a,b,step[:,0]+e,e)
    right = c[:,None] if triple else features(d,c,step[:,2]+e,e)
    u = right[:,None]-left[:,:,None]
    x,r,lw = enclosure(a,b,step[:,0]+e,e,left,u)
    if triple:
        z,s,rw = c[:,None,None], e, np.zeros_like(lw)
    else:
        z,s,rw = enclosure(d,c,step[:,2]+e,e,right,-u.swapaxes(1,2))
        z,s,rw = (v.swapaxes(1,2) for v in (z,s,rw))
    gap = norm(x-z)-r-s-step[:,1,None,None]
    rows = np.arange(len(y))
    pick = gap.reshape(len(y),-1).argmax(1)
    ids = (rows, pick//gap.shape[2], pick%gap.shape[2])
    # Avoid relying on cancellation of nearly equal squared radii.
    scale = 1+np.abs(y).max((1,2))+step.max(1)+e
    return gap[ids]>1.e-7*scale, np.stack([lw[ids],rw[ids]],axis=-1)


def track_cuts(y, times, caps, error):
    """First strict exclusion per four-observation track, zero if retained."""
    n = len(y)
    reason, w = np.zeros(n,'i1'), np.zeros((n,2))
    for k,(a,b,c,d) in enumerate(PROBES,1):
        idx = np.flatnonzero(reason==0)
        if not len(idx):
            break
        if k<=6:
            dt = times[c]-times[b]
            delta = norm(y[idx,b]-y[idx,c])
            failed = delta > (caps[idx]+1.e-10)*dt + 2*error
            reason[idx[failed]] = k
        elif error>0:
            for start in range(0,len(idx),2048):
                ids = idx[start:start+2048]
                steps = caps[ids,None]*np.diff(times[[a,b,c,d]])
                fail, weights = separation(y[ids][:,[a,b,c,d]], steps, error, c==d)
                reason[ids[fail]] = k
                w[ids[fail]] = weights[fail]
    return reason, w


def classify(obs, times, cap, error):
    """Batched anonymous observations. Each result mask is 0, 1, 2 or 3.

    Bit 0 represents the identity permutation, bit 1 the transposition.
    Proof columns are ordered by skipped interior then assignments 000 through 111.
    The sign selects the first (+) or second (-) entrance track.
    """
    x,t = np.asarray(obs,float), np.asarray(times,float)
    if x.ndim!=4 or x.shape[1:]!=(5,2,2) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Need finite [batch,5,2,2] anonymous sets')
    v = np.broadcast_to(np.asarray(cap,float), (len(x),))
    if t.shape!=(5,) or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Need five increasing times')
    if (not np.isfinite(v).all() or np.any(v<0) or not np.isfinite(error) or error<0):
        raise ValueError('Invalid bounds')
    rejections, weights = [], []
    for omit in (1,2,3):
        use = np.arange(5)!=omit
        z = x[:,use][:,SLOTS,ORDER].transpose(0,1,3,2,4)
        codes,w = track_cuts(z.reshape(-1,4,2), t[use], np.repeat(v,16), error)
        codes = codes.reshape(len(x),8,2)
        w = w.reshape(len(x),8,2,2)
        left,right = codes.transpose(2,0,1)
        first = (right==0)|((left>0)&(left<=right))
        rejections.append(np.where(first,left,-right))
        weights.append(np.where(first[...,None],w[:,:,0],w[:,:,1]))
    reason = np.concatenate(rejections,axis=1)
    alive = (np.abs(reason)[:,None,:] > np.array(CUTS)[None,:,None]) | (reason[:,None,:]==0)
    # Last assignment bit varies fastest. Each assignment binds both trajectories.
    masks = (alive[:,:,0::2].any(-1).astype('u1')+2*alive[:,:,1::2].any(-1).astype('u1'))
    return masks, reason, np.concatenate(weights,axis=1)


def diagnose(positions, times, cap, error):
    masks, reasons, weights = classify(np.array([positions]), times, cap, error)
    possible = ([0,1],[1,0])
    out = {rule:[v for i,v in enumerate(possible) if m & (1<<i)]
           for rule,m in zip(RULES,masks[0])}
    return dict(candidates=out, reasons=reasons[0].tolist(), weights=weights[0].tolist())


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('observation',type=Path)
    row = json.loads(p.parse_args().observation.read_text(encoding='utf-8'))
    print(json.dumps(diagnose(**row),indent=2))
