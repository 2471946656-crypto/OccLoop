"""Three independently driven anonymous parts. No lanes, triggers, swap bits or identity cues."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from b45_bank import render,sensor,setup,extract,fill
from b451_grid import BASE, P, V, A, FOLDS, OBS, STAMPS, file

CHECK = .7+np.linspace(-.94,.94,95)


def vectors(rng,low,high,shape):
    angles = rng.uniform(-np.pi,np.pi,shape)
    return np.stack([np.cos(angles),np.sin(angles)],-1)*rng.uniform(low,high,shape)[...,None]


def propose(rng,spline,n):
    p = np.zeros((n,3,12))
    p[:,:,:2] = rng.uniform(-.36,.36,(n,3,2))
    if spline:
        knots = vectors(rng,.06,V,(n,3,5))
        for j in range(1,5):
            prev = knots[:,:,j-1]
            change = knots[:,:,j]-prev
            knots[:,:,j] = prev+change*np.minimum(1.,.5*A/np.linalg.norm(change,axis=-1,keepdims=True))
        p[:,:,2:] = knots.reshape(n,3,10)
    else:
        p[:,:,2:4] = vectors(rng,.15,V,(n,3))
        p[:,:,4] = rng.uniform(-2.6,2.6,(n,3))
    return p


def trajectory(p,spline,t):
    """Batch × time × object × coordinate. The origin of local time is the gap midpoint."""
    u = np.asarray(t)-.7
    x0 = p[:,None,:,:2]
    if not spline:
        v = p[:,None,:,2:4]
        w = p[:,None,:,4:5]
        rot = np.concatenate([-v[...,1:],v[...,:1]],-1)
        h = u[None,:,None,None]*w*.5
        mean = (np.cos(h)*v+np.sin(h)*rot)*np.sinc(h/np.pi)
        return x0+u[None,:,None,None]*mean
    v = p[:,:,2:].reshape(len(p),3,5,2)
    step = .25*(v[:,:,:-1]+v[:,:,1:])
    x = np.cumsum(np.concatenate([np.zeros_like(step[:,:,:1]),step],2),2)
    k = np.clip(np.floor((u+1.)*2).astype(int),0,3)
    s = (u+1.-.5*k)[None,None,:,None]
    disp = (x[:,:,k]-x[:,:,2:3]+s*(v[:,:,k]+s*(v[:,:,k+1]-v[:,:,k])))
    return x0+disp.transpose(0,2,1,3)


def sample(seed,spline):
    rng = np.random.default_rng([seed,45103])
    for batch in range(500):
        p = propose(rng,spline,48)
        path = trajectory(p,spline,CHECK)
        gap = np.linalg.norm(path-np.roll(path,1,2),axis=-1).min((1,2))
        span = abs(path).max((1,2,3))
        ok = np.flatnonzero((gap>=.15)&(span<=.57))
        if len(ok):
            k = ok[0]
            return p[k],np.array([gap[k],span[k]]),batch*48+k+1
    raise ValueError(seed)


def labels(measured,actual):
    """Only for scoring. Anchor identity expressed in detected lateral order."""
    ids,uncertain = [],False
    for k in (4,5):
        if not np.isfinite(measured[k]).all():
            return 0,True
        dist = np.linalg.norm(measured[k,None]-actual[k,P],axis=-1)
        perm = np.square(dist).sum(1).argmin()
        uncertain |= bool(dist[perm].max()>=.06)
        ids.append(P[perm])
    truth = ids[0].argsort()[ids[1]]
    return int(np.flatnonzero((P==truth).all(1))[0]),uncertain


def degrade(xyz,seed,name):
    r = np.random.default_rng([seed,45104])
    side = int(r.integers(2))
    missing = int(r.integers(3))
    perturbed = xyz.copy()
    if name=='J':
        shifts = vectors(r,.10,.16,(6,))
        perturbed[10:] += np.tile(shifts,(2,1))[:,None,None,:]
    if name=='H':
        # The same shutter side is faulty in each intervention and draw.
        # One real detection is occluded while a decoy of the same shape is visible.
        for tick in range(3*side,3*side+3):
            idx = np.array([10+tick,16+tick])
            for _ in range(2000):
                ghost = r.uniform(-.45,.45,2)
                if np.linalg.norm(ghost-xyz[idx],axis=-1).min()>.16:
                    break
            else:
                raise ValueError('decoy placement')
            perturbed[idx,:,missing] = ghost
    return perturbed,side,missing


def carrier(seed,name,hom):
    spline = name=='S'
    p,limits,trials = sample(seed,spline)
    drift,width = sensor(seed)
    times = STAMPS[:,None]+width[OBS,None]*np.array([-.5,0,.5])
    xyz = trajectory(p[None],spline,times.ravel()).reshape(-1,3,3,2)
    centers = trajectory(p[None],spline,STAMPS)[0]
    observed,side,missing = degrade(xyz,seed,name)
    h,poly = setup(seed,3,True,hom)
    images = render(seed,observed,OBS,drift,h,poly)
    c,valid = extract(images,h,3)
    detected = fill(c,images,h)
    truth,uncertain = labels(detected,centers)
    return dict(seed=seed,motion=p,limits=limits,trials=trials,width=width[OBS],drift=drift,
                actual=centers,observed=observed,side=side,missing=missing,
                hom=h,poly=np.resize(poly,(24,2)),vertices=len(poly),
                frames=images,valid=valid,restored=detected,truth=truth,uncertain=uncertain)


def build(task):
    name,i = task
    with np.load(BASE/'design.npz') as f:
        seeds,keep,hom = f[name+'_seed'][i],f[name+'_keep'][i],f['hom']
    z = [carrier(int(seed),name,hom) for seed in seeds]
    table = {key:np.stack([r[key] for r in z]) for key in z[0]}
    np.savez_compressed(file(name,i),**table,keep=keep)
    return name,i,table['trials'].max(),table['uncertain'].sum()


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('splits',nargs='+',choices=list(FOLDS))
    ap.add_argument('--workers',type=int,default=2)
    args = ap.parse_args()
    (BASE/'bank').mkdir(exist_ok=True)
    tasks = [(name,i) for name in args.splits for i in range(FOLDS[name])]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for info in pool.map(build,tasks):
            print(*info,flush=True)
