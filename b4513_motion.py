"""B45.13. Necessary continuous-motion tests on proposed anonymous assignments.

All inputs are observed positions and public constants. Never pass the motion
family, generator state, release flag, skip truth or an alternate image here.
"""
from itertools import combinations
import numpy as np

from b4512_lens import BITS, ORDER, classify
from b4512_score import predict
from b4513_grid import TIMES, OBS, V, ERROR, D, A, OMEGA, SLEW

# Bits mark a strict failure, not a feasibility certificate.
SPEED, CLEAR, ACCEL, TURN, TUBE = 1,2,4,8,16
SCREENS = dict(speed=1,clear=3,accel=5,turn=9,clear_accel=23,
               clear_turn=11,accel_turn=13,full=31)
FEATURES = ('cartesian_motion','cartesian_change','rotation_motion','rotation_change',
            'peak_speed','peak_cartesian_change','peak_rate','peak_slew',
            'angular_variation','reversal','angular_jerk','cartesian_jerk',
            'initial_rate_change','entry_extrapolation','last_rate_change',
            'history_residual')
I,J = np.array(list(combinations(range(8),2))).T
P,Q,R = np.array(list(combinations(range(8),3))).T
DELTA = 2*ERROR
EPS = 1.e-9


def length(x):
    return np.hypot(x[...,0],x[...,1])


def cross(p,q):
    return p[...,0]*q[...,1]-p[...,1]*q[...,0]


def dot(p,q):
    return (p*q).sum(axis=-1)


def prefix_order(prefix):
    """Map the four earlier slots to the entrance, accepting only unique hops."""
    n = len(prefix)
    order = np.zeros((n,5),int)
    certain = np.ones(n,bool)
    for i in range(3,-1,-1):
        a,b = prefix[:,i],prefix[:,i+1]
        limit = V*(TIMES[i+1]-TIMES[i])+DELTA+EPS
        same = length(a-b).max(1)<=limit
        swap = length(a-b[:,::-1]).max(1)<=limit
        certain &= same^swap
        order[:,i] = order[:,i+1]^swap
    return order,certain


def link_radius(size):
    """Lower bound on radius throughout any measured-to-true connector."""
    lower2 = np.minimum(size,D)**2-.25*DELTA**2
    return np.where(size*size>=D*D+DELTA**2,D,np.sqrt(lower2.clip(min=0)))


def radial_checks(z,t):
    """Geodesic lower bound for two disks and a separate acceleration tube."""
    rho = length(z)
    support = link_radius(rho)
    a,b,h = z[:,I],z[:,J],t[J]-t[I]
    r,s = rho[:,I],rho[:,J]
    d = np.minimum(support[:,I],support[:,J])
    angle = np.arctan2(np.abs(cross(a,b)),dot(a,b))
    x = np.sqrt(np.maximum(0,(r-d)*(r+d)))
    y = np.sqrt(np.maximum(0,(s-d)*(s+d)))
    arc = angle-np.arctan2(x,d)-np.arctan2(y,d)
    shortest = np.where(arc>0,x+y+d*arc,length(b-a))
    obstacle = ((rho.min(1)+DELTA<D-EPS) |
                (shortest>2*V*h+2*DELTA+EPS).any(1))
    # A true relative position lies within DELTA + A h² s(1-s) of the chord.
    vec = b-a
    u = (-dot(a,vec)/np.maximum(1.e-30,dot(vec,vec))).clip(0,1)
    projected = length(a+u[...,None]*vec)+A*h*h*u*(1-u)
    middle = length((a+b)/2)+.25*A*h*h
    tube = (np.minimum(projected,middle)+DELTA<D-EPS).any(1)
    return obstacle,tube


def direction_check(y,t):
    """A speed vector may change continuously, including through zero speed."""
    l,r = t[Q]-t[P],t[R]-t[Q]
    v1 = (y[:,Q]-y[:,P])/l[None,:,None,None]
    v2 = (y[:,R]-y[:,Q])/r[None,:,None,None]
    bound = .5*A*(l+r)+DELTA*(1/l+1/r)
    return (length(v1-v2).max(2)>bound+EPS).any(1)


def lower_rate(change,h):
    """Smallest endpoint rate compatible with a lower displacement requirement."""
    need = change-EPS
    unsaturated = need/h-.5*SLEW*h
    saturated = OMEGA-np.sqrt(np.maximum(0,2*SLEW*(OMEGA*h-need)))
    return np.where(need<=OMEGA*h-.5*SLEW*h*h,unsaturated,saturated).clip(-OMEGA,OMEGA)


def rotation(z):
    a,b = z[:,:-1],z[:,1:]
    return np.arctan2(cross(a,b),dot(a,b))


def turn_check(z,t,signed):
    """Unwrap only where the whole admitted step range avoids the pi branch."""
    rho = length(z)
    allowance = np.arcsin(np.minimum(1,DELTA/np.maximum(rho,1.e-30)))
    unambiguous = (rho.min(1)>DELTA+EPS)&(
        OMEGA*np.diff(t)+allowance[:,:-1]+allowance[:,1:]<np.pi-EPS).all(1)
    unwrapped = np.c_[np.zeros(len(z)),signed.cumsum(1)]
    displacement = unwrapped[:,J]-unwrapped[:,I]
    error = allowance[:,I]+allowance[:,J]
    h = t[J]-t[I]
    bad = (np.abs(displacement)>OMEGA*h+error+EPS).any(1)
    lo = lower_rate(displacement-error,h)
    hi = -lower_rate(-displacement-error,h)
    lower,upper = [],[]
    for i in range(8):
        incident = (I==i)|(J==i)
        lower.append(lo[:,incident].max(1))
        upper.append(hi[:,incident].min(1))
    # A Lipschitz velocity must respect every other time's bounds.
    for k in range(1,8):
        step = SLEW*(t[k]-t[k-1])
        lower[k] = np.maximum(lower[k],lower[k-1]-step)
        upper[k] = np.minimum(upper[k],upper[k-1]+step)
    conflict = (np.array(lower)>np.array(upper)+1.e-7).any(0)
    return unambiguous & (bad|conflict)


def features(y,t,signed):
    """Symmetric under translation, global orthogonal changes and relabeling."""
    h = np.diff(t)
    d = h[1:]+h[:-1]
    centers = (t[1:]+t[:-1])/2
    jerk_dt = np.diff((centers[1:]+centers[:-1])/2)
    vel = np.diff(y,axis=1)/h[None,:,None,None]
    dv = np.diff(vel,axis=1)
    acc = 2*dv/d[None,:,None,None]
    rate = signed/h
    dw = np.diff(rate,axis=1)
    alpha = 2*dw/d
    mean_rate = signed[:,:4].sum(1)/(t[4]-t[0])
    scale = .5*length(y[:,:5,1]-y[:,:5,0]).mean(1)**2
    displacements = signed[:,4:].cumsum(1)
    residual = displacements-mean_rate[:,None]*(t[5:]-t[4])
    return np.column_stack([
        (np.square(vel).sum((2,3))*h).sum(1),
        (np.square(dv).sum((2,3))/d).sum(1),
        scale*(np.square(rate)*h).sum(1),
        scale*(np.square(dw)/d).sum(1),
        length(vel).max((1,2)),length(acc).max((1,2)),
        abs(rate).max(1),abs(alpha).max(1),abs(dw).sum(1),
        abs(signed).sum(1)-abs(signed.sum(1)),
        (np.diff(alpha,axis=1)**2/jerk_dt).sum(1),
        (np.square(np.diff(acc,axis=1)).sum((2,3))/jerk_dt).sum(1),
        abs(dw[:,3]),abs(rate[:,4]-mean_rate),abs(dw[:,-1]),
        np.square(residual).mean(1)])


def analyze(y,t):
    """Each row contains eight retained sets already ordered by one hypothesis."""
    z = y[:,:,1]-y[:,:,0]
    theta = rotation(z)
    clear,tube = radial_checks(z,t)
    accel = direction_check(y,t)
    turn = turn_check(z,t,theta)
    codes = CLEAR*clear+ACCEL*accel+TURN*turn+TUBE*tube
    return codes,features(y,t,theta)


def screen(raw):
    """Rows are nine anonymous pairs. Never use another row as side information."""
    x = np.asarray(raw,float)
    if x.ndim!=4 or x.shape[1:]!=(9,2,2):
        raise ValueError('Need nine anonymous 2D pairs per input')
    valid = np.isfinite(x[:,4:]).all((1,2,3))
    prefix = np.isfinite(x[:,:5]).all((1,2,3))
    n = len(x)
    plain = np.full((n,5),-1,'i1')
    if valid.any():
        plain[valid] = predict(x[valid,4:])
    order,unique = prefix_order(x[:,:5])
    rows = np.flatnonzero(valid&prefix&unique)
    cuts = np.full((n,24),SPEED,'u1')
    cost = np.zeros((n,24,len(FEATURES)))
    if len(rows):
        past = x[rows,:4][np.arange(len(rows))[:,None,None],np.arange(4)[None,:,None],
                          np.stack([order[rows,:4],1-order[rows,:4]],axis=-1)]
        _,reasons,_ = classify(x[rows,4:],OBS,V,ERROR)
        for omit in (1,2,3):
            idx = np.delete(np.arange(5),omit)
            time = np.r_[TIMES[:4],OBS[idx]]
            off = (omit-1)*8
            a,b = np.nonzero(reasons[:,off:off+8]==0)
            if not len(a):
                continue
            future = x[rows[a,None,None],idx[None,:,None]+4,ORDER[b]]
            y = np.concatenate([past[a],future],axis=1)
            # All retained pairs across the prefix as well as the gap.
            good = (length(y[:,I]-y[:,J]).max(2)<=V*(time[J]-time[I])+DELTA+EPS).all(1)
            if not good.any():
                continue
            target = (rows[a[good]],off+b[good])
            cuts[target],cost[target] = analyze(y[good],time)
    return dict(valid=valid,prefix=prefix,unique=unique,controls=plain,
                order=order.astype('i1'),cuts=cuts,features=cost)


def candidates(cuts,screen_name):
    return (cuts & SCREENS[screen_name])==0


def exit_mask(ok,available):
    mask = ok[:,::2].any(1).astype('u1')+2*ok[:,1::2].any(1).astype('u1')
    return np.where(available,mask,4).astype('u1')
