"""Unknown turn time and speed magnitude on the original set of retained paths."""
from itertools import product
import numpy as np
from b4515f_policy import (EPS, OMEGA, TIMES, BITS, PARENTS, coordinates, prefix_order,
                           METHODS as BASE)

ARMS = ['zero','one','two','free','post','agree']
METHODS = [k+'_'+p for k in ARMS for p in PARENTS] + BASE


def signs(n,changes):
    return np.array([a for a in product((-1,1),repeat=n)
                     if sum(i!=j for i,j in zip(a,a[1:]))==changes],dtype='i1')


def reachable(a,e,t,S):
    """Run all sign patterns side-by-side. A 0 entry allows either direction."""
    if a.shape!=e.shape or S.shape[1]+1!=a.shape[1] or len(t)!=a.shape[1]:
        raise ValueError('Input dimensions disagree')
    lo,hi=a-e,a+e
    x,y=lo[:,0,None],hi[:,0,None]
    feasible=np.ones((len(a),len(S)),bool)
    for j,b in enumerate(OMEGA*np.diff(t),1):
        z=S[:,j-1]
        x=np.maximum(x-b*(z<=0),lo[:,j,None])
        y=np.minimum(y+b*(z>=0),hi[:,j,None])
        feasible &= x<=y+EPS
    return feasible.any(axis=1)


def support(a,e,t):
    unrestricted=reachable(a,e,t,np.zeros((1,7),'i1'))
    flags=8*unrestricted.astype('u1')
    # A path that works with fewer turns is included in all larger allowances.
    remain=np.where(unrestricted)[0]
    for j,code in enumerate((7,6,4)):
        if not len(remain):
            break
        ok=reachable(a[remain],e[remain],t,signs(7,j))
        flags[remain[ok]]+=code
        remain=remain[~ok]
    post=reachable(a[:,4:],e[:,4:],t[4:],np.vstack([signs(3,j) for j in (0,1)]))
    flags[post]+=16
    assert not ((flags&2!=0)&(flags&16==0)).any()
    return flags


def options(x,cuts,safe,prior):
    """No labels, no family, no observed status, no access to the actual skipped time."""
    if x.shape[1:]!=(9,2,2) or cuts.shape!=(len(x),24) or not np.isfinite(x).all():
        raise ValueError('Bad input')
    order,known=prefix_order(x[:,:5])
    assert (known|~safe).all()
    axis=x[:,:,1]-x[:,:,0]
    prefix=axis[:,:4]*(1-2*order[:,:4,None])
    valid=(cuts&3)==0
    flags=np.zeros_like(cuts,dtype='u1')
    for k in (1,2,3):
        offset=(k-1)*8
        row,col=np.nonzero(valid[:,offset:offset+8]&safe[:,None])
        if not len(row):
            continue
        j=np.delete(np.arange(4,9),k)
        z=axis[row][:,j]*(1-2*BITS[col,:,None])
        t=np.r_[TIMES[:4],TIMES[j]]
        a,e,ok=coordinates(np.concatenate([prefix[row],z],axis=1),t)
        assert ok.all()
        flags[row,col+offset]=support(a,e,t)
    both=valid[:,::2].any(1)&valid[:,1::2].any(1)
    vote=np.full((len(x),len(ARMS)),-1,'i1')
    for j in range(5):
        possible=(flags&(1<<j))!=0
        left=possible[:,::2].any(1)
        right=possible[:,1::2].any(1)
        take=both&(left^right)
        vote[take,j]=right[take]
    vote[:,5]=np.where(vote[:,1]==prior,prior,-1)
    return flags,vote


def expand(d):
    shape=d['mask'].shape
    flags,votes=options(d['center'].reshape(-1,9,2,2),d['cuts'].reshape(-1,24),
                        d['safe'].ravel(),d['advice'][...,2].ravel())
    votes=votes.reshape(*shape,len(ARMS))
    branches=d['strategies'][...,[BASE.index(p) for p in PARENTS],:]
    action=np.where(votes[...,None,None]>=0,votes[...,None,None],branches[...,None,:,:])
    total=np.concatenate([action.reshape(*shape,-1,2),d['strategies']],axis=-2)
    assert total.shape==shape+(len(METHODS),2)
    return dict(angular=flags.reshape(*shape,24),replies=votes,policies=total)
