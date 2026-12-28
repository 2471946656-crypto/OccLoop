"""Alternative formulations for independent numerical audits of B45.13.

No imports of the B45.13 motion filters, ranking implementation or generator.
"""
from itertools import combinations, product
import numpy as np
from b4512_verify import primal

T = np.array([-4,-3,-2,-1,0,3,4,5,8])/4.
BITS = np.array([[0,*p] for p in product((0,1),repeat=3)])
I,J = np.triu_indices(8,1)
P,Q,R = np.array(list(combinations(range(8),3))).T


def size(x):
    return np.linalg.norm(x,axis=-1)


def route_prefix(p):
    delta = p[:,:,0]-p[:,:,1]
    swaps = (delta[:,:-1]*delta[:,1:]).sum(2)<0
    swapped = np.logical_xor.accumulate(swaps[:,::-1],1)[:,::-1].astype(int)
    # Independently count admissible backward hops.
    first,second = p[:,:-1],p[:,1:]
    same = size(first-second).max(2)<=.08+1.e-9
    other = size(first-second[:,:,::-1]).max(2)<=.08+1.e-9
    return swapped,(same^other).all(1)


def separation(z,t):
    r = size(z)
    low = np.where(r*r>=.14**2+.04**2,.14,
                   np.sqrt(np.maximum(0,np.minimum(.14**2,r*r)-.02**2)))
    p,q = z[:,I],z[:,J]
    l,h = r[:,I],r[:,J]
    b = np.minimum(low[:,I],low[:,J])
    step = t[J]-t[I]
    angle = np.arccos(((p*q).sum(2)/np.maximum(1.e-30,l*h)).clip(-1,1))
    ca = np.arccos((b/np.maximum(l,1.e-30)).clip(0,1))
    cb = np.arccos((b/np.maximum(h,1.e-30)).clip(0,1))
    around = l*np.sin(ca)+h*np.sin(cb)+b*(angle-ca-cb)
    travel = np.where(angle>ca+cb,around,size(p-q))
    failed = ((r.min(1)<.10-1.e-9)|(travel-.08>.32*step+1.e-9).any(1))
    # Evaluate the same two times by interpolating relative positions explicitly.
    along = (((p-q)*p).sum(2)/np.maximum(1.e-30,((p-q)**2).sum(2))).clip(0,1)
    tube = np.zeros(len(z),bool)
    for f in (np.full_like(along,.5),along):
        a,b = step*f,step*(1-f)
        dist = size(b[:,:,None]*p+a[:,:,None]*q)/step
        tube |= (dist+.04+.40*a*b<.14-1.e-9).any(1)
    return failed,tube


def translation(x,t):
    """Bound interpolation residual directly instead of comparing velocities."""
    left,right = t[Q]-t[P],t[R]-t[Q]
    fraction = (left/(left+right))[None,:,None,None]
    middle = x[:,P]*(1-fraction)+x[:,R]*fraction
    bound = .04+.20*left*right+1.e-9*left*right/(left+right)
    return (size(x[:,Q]-middle).max(2)>bound).any(1)


def turning(z,t):
    """Use bisection on integrated clipped angular velocity and all node pairs."""
    phase = np.unwrap(np.arctan2(z[:,:,1],z[:,:,0]),axis=1)
    radius = size(z)
    uncertainty = np.arctan2(.04,np.sqrt((radius**2-.04**2).clip(min=0)))
    active = (radius.min(1)>.04+1.e-9)&(
        np.diff(t)*1.70+uncertainty[:,:-1]+uncertainty[:,1:]<np.pi-1.e-9).all(1)
    dt = t[J]-t[I]
    turn = phase[:,J]-phase[:,I]
    lim = uncertainty[:,I]+uncertainty[:,J]+1.e-9
    must = np.stack([turn-lim,-turn-lim])
    fail = (must>1.70*dt).any((0,2))
    lo,hi = np.full_like(must,-1.7),np.full_like(must,1.7)
    for _ in range(37):
        u = .5*(lo+hi)
        rise = np.minimum((1.7-u)/3.2,dt)
        integral = (u+1.6*rise)*rise+(dt-rise)*1.70
        small = integral<must
        lo,hi = np.where(small,u,lo),np.where(small,hi,u)
    limits = np.stack([hi[:,:,(I==k)|(J==k)].max(2) for k in range(8)],axis=2)
    pair = limits[0,:,:,None]+limits[1,:,None,:]
    fail |= (pair>3.20*np.abs(t[:,None]-t[None])+1.e-7).any((1,2))
    return active&fail,phase


def feature_check(x,t,angle):
    """Reconstruct the 16 columns from time derivatives in a different order."""
    step = np.diff(t)
    mid = (t[1:]+t[:-1])/2
    close = np.diff(mid)
    jerk_dt = .5*(mid[2:]-mid[:-2])
    v = (x[:,1:]-x[:,:-1])/step[None,:,None,None]
    a = (v[:,1:]-v[:,:-1])/close[None,:,None,None]
    w = (angle[:,1:]-angle[:,:-1])/step
    alpha = np.diff(w,axis=1)/close
    size_sq = 2*(size(x[:,:5,0]-x[:,:5,1]).sum(1)/10)**2
    mean = (angle[:,4]-angle[:,0])/(t[4]-t[0])
    res = angle[:,5:]-angle[:,4,None]-(t[5:]-t[4])*mean[:,None]
    return np.array([
        np.einsum('abcd,abcd,b->a',v,v,step),
        np.einsum('abcd,abcd,b->a',a,a,close/2),
        (w*w@step)*size_sq,(alpha*alpha@(close/2))*size_sq,
        size(v).max((1,2)),size(a).max((1,2)),abs(w).max(1),abs(alpha).max(1),
        abs(alpha)@close,abs(w)@step-abs(angle[:,-1]-angle[:,0]),
        np.square(np.diff(alpha,axis=1))@(1/jerk_dt),
        np.square(np.diff(a,axis=1)).sum((2,3))@(1/jerk_dt),
        abs(w[:,4]-w[:,3]),abs(w[:,4]-mean),abs(w[:,-1]-w[:,-2]),
        np.mean(res*res,axis=1)]).T


def rescreen(raw):
    """Fully enumerate every ordered track, even when the earlier screen cut it."""
    n = len(raw)
    good = np.isfinite(raw).all((1,2,3))
    prior,unique = route_prefix(raw[:,:5])
    good &= unique
    ok = np.flatnonzero(good)
    code = np.ones((n,24),'u1')
    features = np.zeros((n,24,16))
    for skip in (5,6,7):
        use = np.delete(np.arange(9),skip)
        t = T[use]
        rows,paths = [],[]
        for row in BITS:
            labels = np.column_stack([prior[ok],np.broadcast_to(row,(len(ok),4))])
            i = np.arange(len(ok))[:,None]
            seq = raw[ok][:,use]
            y = np.stack([seq[i,np.arange(8),labels],seq[i,np.arange(8),1-labels]],axis=2)
            paths.append(y)
        y = np.stack(paths,1).reshape(-1,8,2,2)
        track = y[:,4:].transpose(0,2,1,3).reshape(-1,4,2)
        lens = primal(track,t[4:],.16,.020)[:,3].reshape(-1,2).all(1)
        distances = size(y[:,J]-y[:,I]).max(2)
        accepted = lens & (distances<=.16*(t[J]-t[I])+.04+1.e-9).all(1)
        where = np.flatnonzero(accepted)
        for start in range(0,len(where),256):
            pick = where[start:start+256]
            x = y[pick]
            z = x[:,:,0]-x[:,:,1]
            detour,tube = separation(z,t)
            accel = translation(x,t)
            turn,angle = turning(z,t)
            ix = (ok[pick//8],(skip-5)*8+pick%8)
            code[ix] = 2*detour+4*accel+8*turn+16*tube
            features[ix] = feature_check(x,t,angle)
    return code,features,good


def recompute(costs,codes,metadata,model,old):
    thresholds = dict(speed=1,clear=3,accel=5,turn=9,clear_accel=23,
                      clear_turn=11,accel_turn=13,full=31)
    learned = (costs/np.array(model['ranker']['scale'])*model['ranker']['beta']).sum(2)
    def energy(key):
        mix,w = model[key]['config'] if key!='old' else (0.,.08)
        v,a,u,b = np.moveaxis(costs[:,:,:4],2,0)
        joint = a+(b-a)*mix
        return joint if w is None else v+(u-v)*mix+w*joint
    metric = dict(dp=energy('speed'),matched=energy('full'),cartesian=energy('old'),rank=learned)
    results,columns = {},{}
    for label in metadata['routed']:
        kind,name = label.split('_',1)
        permitted = (codes&thresholds[name])==0
        values = np.where(permitted,metric[kind],np.inf)
        # First group columns by exit to resolve ties in favor of identity.
        indices = np.r_[np.arange(0,24,2),np.arange(1,24,2)]
        columns[label] = np.where(permitted.any(1),indices[values[:,indices].argmin(1)],-1)
        fallback = old[:,3] if name=='speed' else results['dp_speed']
        col = columns[label]
        results[label] = np.where(col<0,fallback,col%2)
    return (np.column_stack([old]+[results[k] for k in metadata['methods'][5:]]),
            np.column_stack([columns[k] for k in metadata['routed']]))
