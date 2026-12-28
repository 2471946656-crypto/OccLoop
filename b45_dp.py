"""Three successive assignment edges, arbitrary data dimension, unequal sample intervals."""
from functools import lru_cache
from itertools import permutations
import numpy as np


@lru_cache(maxsize=4)
def tables(n):
    p = np.array(list(permutations(range(n))))
    return p,p.argsort(1)


def velocity(outside,step):
    """Five anonymous frames, boundary first. Sign step according to direction."""
    p,_ = tables(outside.shape[2])
    anchor = outside[:,0]
    v = np.zeros_like(anchor,dtype=float)
    for k,other in enumerate(outside.transpose(1,0,2,3)):
        if k:
            costs = np.square(anchor[:,None]-other[:,p]).sum((2,3))
            anchor = other[np.arange(len(other))[:,None],p[costs.argmin(1)]]
        v += (k-2)*anchor
    return v/(10*step)


def residuals(x,y):
    """All squared Euclidean costs, avoiding a five-dimensional n! by n! tensor."""
    a,b = (z.reshape(*z.shape[:2],-1) for z in (x,y))
    return (a*a).sum(2)[:,:,None]+(b*b).sum(2)[:,None,:]-2*(a@b.transpose(0,2,1))


def compose(p,q,r):
    """Three mappings from earlier to later, returned as exit-to-entrance labels."""
    i = np.arange(len(p))[:,None]
    return r[i,q[i,p]].argsort(1)


def solve(a,b,c,d,inlet,outlet,dt,step,diagnostics=False):
    """Batched exact DP. No truth labels. dt has shape (batch, 3)."""
    p,inv = tables(a.shape[1])
    row = np.arange(len(a))
    l,m,r = dt.T[:,:,None,None,None]
    u = (b[:,p]-a[:,None])/l
    w = (c[:,p]-b[:,None])/m
    z = (d[:,p]-c[:,None])/r
    prev = (b[:,None]-a[:,inv])/l
    mid = (c[:,None]-b[:,inv])/m
    end = (d[:,None]-c[:,inv])/r
    cost0 = np.square(u-inlet[:,None]).sum((2,3))*2/(step+dt[:,0:1])
    cost3 = np.square(end-outlet[:,None]).sum((2,3))*2/(step+dt[:,2:])
    # Conditional on the middle-edge mapping, minimize the two sides independently.
    left = cost0[:,:,None]+residuals(prev,w)*2/(l+m)[...,0]
    right = cost3[:,None,:]+residuals(mid,z)*2/(m+r)[...,0]
    j = (left.min(1)+right.min(2)).argmin(1)
    i = left.argmin(1)[row,j]
    k = right.argmin(2)[row,j]
    result = dict(dp=compose(p[i],p[j],p[k]))
    if diagnostics:
        sq = [np.square(v).sum(3) for v in (u,w,z)]
        result['speed'] = compose(*(p[x.sum(2).argmin(1)] for x in sq))
        rates = np.sqrt(np.stack([x.max(2) for x in sq],1))
        order = rates.argsort(2)
        cuts = np.take_along_axis(rates,order[:,:,:2],axis=2)
        result['lower'] = cuts[:,:,0].max(1)
        result['upper'] = cuts[:,:,1].min(1)
        result['bottle'] = compose(*(p[v] for v in order[:,:,0].T))
    return result
