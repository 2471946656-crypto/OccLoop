"""Continuous one-change angular profiles. A trajectory score, never an exclusion."""
from functools import lru_cache
import numpy as np
from b4513_motion import rotation, length
from b4512_lens import BITS
from b4513_grid import TIMES

EXTRA = ('line_mse','reflection_mse','hinge_mse','line_rms','reflection_rms','hinge_rms')


@lru_cache(None)
def residual_matrices(stamp):
    t = np.asarray(stamp)
    def projector(x):
        return np.eye(len(x))-x@np.linalg.pinv(x)
    one = np.ones(len(t))
    line = projector(np.stack([one,t],1))
    reflect,hinge = [],[]
    for knot in t[1:-1]:
        reflect.append(projector(np.stack([one,abs(t-knot)],1)))
        hinge.append(projector(np.stack([one,t,np.maximum(t-knot,0.)],1)))
    return line,np.stack(reflect),np.stack(hinge)


def profiles(theta,t):
    """Minimum squared residual over a continuous breakpoint.

    Test boundary knots and the independent within-interval line solutions
    when they meet in the respective gap. For the reflection, fit one slope
    constrained to change sign. For the hinge, the two slopes are free.
    """
    linear,bent,free = residual_matrices(tuple(t))
    line = np.mean((theta@linear)**2,axis=1)
    mirror = np.minimum(line,np.mean(np.square(theta@bent),axis=2).min(0))
    hinge = np.minimum(line,np.mean(np.square(theta@free),axis=2).min(0))
    for k in range(1,len(t)):
        a,b = t[:k],t[k:]
        u,w = a-a.mean(),b-b.mean()
        l,r = theta[:,:k],theta[:,k:]
        p,q = l.mean(1),r.mean(1)
        x,y = l-p[:,None],r-q[:,None]
        lm,rm = x@u,y@w
        v = (lm-rm)/(u@u+w@w)
        # A crossing inside the gap is equivalent to opposite signs at the ends.
        def candidate(m,n,old):
            def gap(s):
                return (p-q)+m*(s-a.mean())-n*(s-b.mean())
            inside = gap(a[-1])*gap(b[0])<=0
            err = (((x-m[:,None]*u)**2).sum(1)+((y-n[:,None]*w)**2).sum(1))/len(t)
            return np.where(inside,np.minimum(old,err),old)
        mirror = candidate(v,-v,mirror)
        if min(len(a),len(b))>1:
            hinge = candidate(lm/(u@u),rm/(w@w),hinge)
    return np.column_stack([line,mirror,hinge])


def profile_features(raw,order,cuts):
    """Fit every candidate that passes speed and diameter. No fault labels."""
    axis = raw[:,:,1]-raw[:,:,0]
    scale = .5*length(axis[:,:5]).mean(1)**2
    z = np.zeros((len(raw),24,3))
    for omitted in (1,2,3):
        start = (omitted-1)*8
        i,j = np.nonzero((cuts[:,start:start+8]&3)==0)
        if not len(i):
            continue
        use = np.delete(np.arange(9),4+omitted)
        bits = np.column_stack([order[i,:4],BITS[j]])
        oriented = axis[i][:,use]*(1-2*bits[:,:,None])
        phi = np.c_[np.zeros(len(i)),rotation(oriented).cumsum(axis=1)]
        z[i,start+j] = profiles(phi,TIMES[use])
    return np.concatenate([z,np.sqrt(z)],axis=2),scale
