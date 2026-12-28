"""Paired changes of the object and the moving camera on unseen carrier trajectories."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from b451_bank import (sample,trajectory,vectors,CHECK,sensor,setup,render,
                       labels,extract,fill)
from b452_grid import ROOT, SCENES, LAWS, IDS, TIMES, V,A,file


def wave_params(r,n):
    p = np.zeros((n,3,12))
    p[:,:,:2] = r.uniform(-.36,.36,(n,3,2))
    constant = vectors(r,.055,.30,(n,3))
    rate = r.uniform(2.5,6.3,(n,3))
    axes = vectors(r,.08,.42,(n,3,2))
    sigma = np.linalg.svd(axes,compute_uv=False)[:,:,0]
    bound = np.minimum(V-np.linalg.norm(constant,axis=-1),A/rate)
    factor = r.uniform(.80,1.,(n,3))*bound/sigma
    p[:,:,2:4] = constant
    p[:,:,4:8] = (axes*factor[:,:,None,None]).reshape(n,3,4)
    p[:,:,8] = rate
    return p


def path(p,law,t):
    if law=='T':
        return trajectory(p,False,t)
    u = np.asarray(t)[None,:,None,None]-.7
    x,a,b,c = [p[:,None,:,j:j+2] for j in [0,2,4,6]]
    w = p[:,None,:,8:9]
    return x+a*u+(b*np.sin(w*u)+c*(1-np.cos(w*u)))/w


def choose(seed,law):
    if law=='T':
        return sample(seed,False)
    rng = np.random.default_rng([seed,45203])
    for batch in range(500):
        p = wave_params(rng,48)
        motion = path(p,law,CHECK)
        gap = np.linalg.norm(motion-np.roll(motion,1,2),axis=-1).min((1,2))
        span = abs(motion).max((1,2,3))
        ok = np.flatnonzero((gap>=.15)&(span<=.57))
        if len(ok):
            k = ok[0]
            return p[k],np.array([gap[k],span[k]]),batch*48+k+1
    raise ValueError(seed)


def distort(seed,p,law,xyz,shutters):
    r = np.random.default_rng([seed,45204])
    side,missing = int(r.integers(2)),int(r.integers(3))
    shift = np.tile(vectors(r,.10,.16,(2,)),(2,1))[:,None,None,:]
    clean = xyz[10:]
    changed = np.array([side,side+2])
    old = clean.copy()
    old[changed] = path(p[None],law,shutters[10:][changed].ravel()-.37).reshape(2,3,3,2)
    ghost = clean.copy()
    for _ in range(4000):
        obj = r.uniform(-.45,.45,2)
        if np.linalg.norm(obj-clean[changed],axis=-1).min()>.16:
            break
    else:
        raise ValueError('ghost placement')
    ghost[changed,:,missing] = obj
    near = clean.copy()
    others = np.delete(clean[changed],missing,axis=2)
    origin = clean[changed,:,missing].mean((0,1))
    for _ in range(4000):
        obj = origin+vectors(r,.10,.18,())
        if abs(obj).max()<=.62 and np.linalg.norm(obj-others,axis=-1).min()>.15:
            break
    else:
        raise ValueError('near placement')
    near[changed,:,missing] = obj
    return np.stack([clean,clean+shift,ghost,ghost+shift,old,near]),side,missing


def carrier(seed,law,hom):
    p,limits,trials = choose(seed,law)
    drift,width = sensor(seed)
    shutters = TIMES[:,None]+width[IDS,None]*np.array([-.5,0,.5])
    xyz = path(p[None],law,shutters.ravel()).reshape(14,3,3,2)
    actual = path(p[None],law,TIMES)[0]
    variants,side,missing = distort(seed,p,law,xyz,shutters)
    h,poly = setup(seed,3,True,hom)
    idx = np.r_[IDS[:10],np.tile(IDS[10:],len(SCENES))]
    images = render(seed,np.concatenate([xyz[:10],variants.reshape(-1,3,3,2)]),idx,drift,h,poly)
    c,valid = extract(images,h,3)
    detected = fill(c,images,h)
    y,uncertain = labels(detected,actual)
    return dict(seed=seed,motion=p,limits=limits,trials=trials,width=width[IDS],drift=drift,
                actual=actual,observed=variants,side=side,missing=missing,hom=h,
                poly=np.resize(poly,(24,2)),vertices=len(poly),frames=images,valid=valid,
                restored=detected,truth=y,uncertain=uncertain)


def build(item):
    law,j = item
    with np.load(ROOT/'design.npz') as d:
        keep,hom,seeds = d[law+'_keep'][j],d['hom'],d[law+'_seed'][j]
    rows = [carrier(int(seed),law,hom) for seed in seeds]
    bank = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(file(law,j),**bank,keep=keep)
    return law,j,int(bank['trials'].max()),int(bank['uncertain'].sum())


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    (ROOT/'bank').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(build,[(law,j) for law in LAWS for j in range(20)]):
            print(*row,flush=True)
