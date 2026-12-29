"""Conditional angular evidence. A vote can reorder possible exits, never remove them."""
from itertools import combinations
import numpy as np
from b4512_lens import BITS
from b4513_motion import TIMES, OMEGA, ERROR, prefix_order, rotation
from b4515e_policy import METHODS as OLD

EPS = 1.e-9
ARMS = ['continue','reverse','either','after']
PARENTS = ['pair','local','guard_dp','anchor','peak','dp32','blind','ignore']
METHODS = [arm+'_'+name for arm in ARMS for name in PARENTS] + OLD


def interval(angle, radius, stamp):
    """Eliminate the intercept. At fixed slope all phase intervals must intersect."""
    i,j = np.asarray(list(combinations(range(len(stamp)),2))).T
    dt = stamp[j]-stamp[i]
    center = angle[:,j]-angle[:,i]
    error = radius[:,i]+radius[:,j]
    distinct = dt != 0
    parallel = (abs(center[:,~distinct]) <= error[:,~distinct]+EPS).all(1)
    lo = np.full(len(angle), -OMEGA)
    hi = -lo
    if distinct.any():
        change = center[:,distinct]/dt[distinct]
        tol = error[:,distinct]/abs(dt[distinct])
        lo = np.maximum(lo,(change-tol).max(1))
        hi = np.minimum(hi,(change+tol).min(1))
    return lo, hi, parallel & (lo <= hi+EPS)


def coordinates(z, t):
    length = np.hypot(z[...,0],z[...,1])
    epsilon = np.arcsin(np.minimum(1., 2*ERROR/np.maximum(length,1.e-30)))
    safe = (length > 2*ERROR+EPS).all(1)
    safe &= (OMEGA*np.diff(t) + epsilon[:,:-1]+epsilon[:,1:] < np.pi-EPS).all(1)
    phase = np.column_stack([np.zeros(len(z)),rotation(z).cumsum(1)])
    return phase, epsilon, safe


def advice(center, cuts):
    """Only measured centers and original screen flags are available here."""
    if center.shape[1:]!=(9,2,2) or cuts.shape!=(len(center),24) or not np.isfinite(center).all():
        raise ValueError('Invalid input')
    n=len(center)
    raw=center[:,:,1]-center[:,:,0]
    order, known=prefix_order(center[:,:5])
    prefix=raw[:,:5]*(1-2*order[...,None])
    theta, error, safe=coordinates(prefix,TIMES[:5])
    lo, hi, fit=interval(theta,error,TIMES[:5])
    moving=fit & ((lo>EPS)|(hi < -EPS))
    safe &= known
    valid=(cuts&3)==0
    both=valid[:,::2].any(1) & valid[:,1::2].any(1)
    support=np.zeros((n,24),dtype='u1')
    for skipped in (1,2,3):
        off=8*(skipped-1)
        row,col=np.nonzero(valid[:,off:off+8])
        if not len(row):
            continue
        visit=np.delete(np.arange(4,9),skipped)
        t=np.r_[TIMES[:4],TIMES[visit]]
        axes=raw[row][:,visit]*(1-2*BITS[col,:,None])
        track=np.concatenate([prefix[row,:4],axes],axis=1)
        a,e,ok=coordinates(track,t)
        safe[row[~ok]]=False
        keep=interval(a,e,t)[2] & moving[row]
        flip=interval(a,e,-abs(t))[2] & moving[row]
        post=interval(a[:,4:],e[:,4:],t[4:])[2]
        support[row,off+col]=keep.astype('u1')+2*flip+4*post
    support[~safe]=0
    verdicts=[]
    for code in (1,2,3,4):
        feasible=(support&code)!=0
        smaller=feasible[:,::2].any(1)
        larger=feasible[:,1::2].any(1)
        issued=safe & both & (smaller^larger)
        verdicts.append(np.where(issued,larger.astype(int),-1))
    return dict(support=support, prefix_range=np.column_stack([lo,hi]), moving=moving,
                safe=safe, advice=np.column_stack(verdicts).astype('i1'))


def intervene(center,cuts,table):
    """Same recommendation for every parent and for both possible received bits."""
    out=advice(center.reshape(-1,9,2,2),cuts.reshape(-1,24))
    shape=cuts.shape[:-1]
    out={k:v.reshape(*shape,*v.shape[1:]) for k,v in out.items()}
    if table.shape != shape+(len(OLD),2):
        raise ValueError('Unrecognized baseline output')
    parent=table[..., [OLD.index(k) for k in PARENTS], :]
    votes=out['advice'][...,None,None]
    ranked=np.where(votes >= 0, votes, parent[...,None,:,:])
    out['strategies']=np.concatenate([ranked.reshape(*shape,-1,2),table],axis=-2)
    assert out['strategies'].shape == shape+(len(METHODS),2)
    return out
