"""Independent direct geometry plus integer checks of both existence and exclusion.

Uses only NumPy and the Python standard library. No imports of the solver.
"""
from itertools import combinations
from math import isqrt
import numpy as np

TESTS = ((0,0,1,1),(1,1,2,2),(2,2,3,3),(0,0,2,2),(1,1,3,3),(0,0,3,3),
         (0,1,2,2),(0,1,3,3),(0,2,3,3),(1,2,3,3),(0,1,2,3))


def integers(values):
    """Represent the supplied binary floats over one common power of two."""
    frac = [float(v).as_integer_ratio() for v in values]
    unit = max(d for _,d in frac)
    return unit,[n*(unit//d) for n,d in frac]


def d2(a,b):
    return sum((x-y)**2 for x,y in zip(a,b))


def strict_exclusion(y,t,v,e,reason,weights):
    """Check a signed track's exclusion on the exact represented coordinates.

    The caller has already chosen the indicated trajectory. All square roots
    used in a bound on the right side are rounded *up* in integer arithmetic.
    """
    if not 1<=abs(reason)<=11 or not all(0<=x<=1 for x in weights):
        return False
    i,j,k,l = TESTS[abs(reason)-1]
    scale,nums = integers([*y.flat,*t,v,e,*weights])
    pts = [tuple(x*scale for x in nums[m:m+2]) for m in range(0,8,2)]
    times,cap,err = nums[8:12],nums[12],nums[13]*scale

    def ball(a,b,w):
        r = err+cap*abs(times[a]-times[b])
        den = scale-w
        center = tuple(w*x+den*y for x,y in zip(pts[a],pts[b]))
        square = (w*r*r+den*err*err)*scale-w*den*d2(pts[a],pts[b])
        return center,square

    left,r = ball(i,j,nums[14])
    right,s = ball(l,k,nums[15])
    if r<0 or s<0:
        return True
    def above(a):
        return 0 if not a else isqrt(a-1)+1
    travel = cap*(times[k]-times[j])*scale
    return d2(left,right) > (above(r)+above(s)+travel)**2


def feasible_link(y,t,v,e,link):
    """Exact check that two internal positions witness an admissible trajectory."""
    if not np.isfinite(link).all():
        return False
    scale,nums = integers([*y.flat,*link.flat,*t,v,e])
    a,b,c,d,p,q = [nums[i:i+2] for i in range(0,12,2)]
    t0,t1,t2,t3,s,r = nums[12:]
    return (d2(p,b)<=r*r and d2(q,c)<=r*r and
            d2(a,p)*scale**2 <= (r*scale+s*(t1-t0))**2 and
            d2(p,q)*scale**2 <= (s*(t2-t1))**2 and
            d2(q,d)*scale**2 <= (r*scale+s*(t3-t2))**2)


def length(x):
    return np.linalg.norm(x,axis=-1)


def intersections(p,q,r,s):
    """Circle intersections from Heron's formula, with NaN for no vertices."""
    axis = q-p
    d = length(axis)
    valid = (d>0)&(d<=r+s)&(d>=abs(r-s))
    div = np.where(valid,d,1)
    cross = axis[:,::-1]*np.array([-1.,1.])
    base = p+axis*((r*r-s*s+d*d)/(2*div*div))[:,None]
    h = ((d+r+s)*(d+r-s)*(d-r+s)*(r+s-d)).clip(min=0)**.5
    delta = cross*(h/(2*div*div))[:,None]
    return np.where(valid[:,None,None],np.stack([base+delta,base-delta],1),np.nan)


def inside(q,centers,radii):
    return (length(q[:,:,None]-centers[:,None]) <= radii[:,None]+3.e-12).all(-1)


def common(centers,radii):
    """A disk contained in the others or a boundary crossing shared by all."""
    cand = np.concatenate([centers]+[intersections(centers[:,i],centers[:,j],
                           radii[:,i],radii[:,j]) for i,j in combinations(range(centers.shape[1]),2)],1)
    ok = inside(cand,centers,radii)
    return ok.any(1),cand[np.arange(len(ok)),ok.argmax(1)]


def linked(y,t,v,e):
    """Direct primal: overlap, vertex pairs, radial projections and arc pairs."""
    a,b,c,d = y.transpose(1,0,2)
    w = np.broadcast_to(v,(len(y),))
    dt = np.diff(t)
    r = e+w[:,None]*np.array([dt[0],0,0,dt[2]])
    overlap,z = common(y,r)
    left = np.concatenate([y[:,:2],intersections(a,b,r[:,0],r[:,1])],axis=1)
    right = np.concatenate([y[:,2:],intersections(c,d,r[:,2],r[:,3])],axis=1)
    zero = np.zeros((len(y),2))
    rad_l = np.column_stack([r[:,:2],zero])
    rad_r = np.column_stack([r[:,2:],zero])
    indices = np.arange(16)
    ix,iy = indices//4,indices%4
    dif = right[:,iy]-left[:,ix]
    mag = length(dif)
    direction = dif/np.where(mag>0,mag,1)[:,:,None]
    p = left[:,ix]+direction*rad_l[:,ix,None]
    q = right[:,iy]-direction*rad_r[:,iy,None]
    choices = (inside(p,y[:,:2],r[:,:2]) & inside(q,y[:,2:],r[:,2:]) &
               (length(p-q)<=w[:,None]*dt[1]+3.e-12))
    idx = (np.arange(len(y)),choices.argmax(1))
    link = np.stack([p[idx],q[idx]],axis=1)
    link[overlap] = z[overlap,None]
    possible = overlap|choices.any(1)
    link[~possible] = np.nan
    return possible,link


def primal(y,t,v,e):
    """Direct test of each rule on many single tracks with shared times."""
    x = np.asarray(y,float)
    v = np.broadcast_to(v,(len(x),))
    checks = np.stack([length(x[:,i]-x[:,j])<=2*e+v*(t[j]-t[i])+3.e-12
                       for i,j in combinations(range(4),2)],1)
    adjacent,all_pairs = checks[:,[0,3,5]].all(1),checks.all(1)
    good = np.flatnonzero(all_pairs)
    tri,joint = np.zeros((2,len(x)),bool)
    if len(good):
        tri[good] = True
        for i,j,k in combinations(range(4),3):
            radii = e+v[good,None]*np.array([t[j]-t[i],0,t[k]-t[j]])
            tri[good] &= common(x[good][:,[i,j,k]],radii)[0]
        for start in range(0,len(good),2048):
            ids = good[start:start+2048]
            joint[ids] = linked(x[ids],t,v[ids],e)[0]
    return np.stack([adjacent,all_pairs,tri,joint],axis=1)
