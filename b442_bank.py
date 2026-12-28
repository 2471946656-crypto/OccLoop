"""B44.2 independent locked trials, using the B41 optics and V003 projections."""
from concurrent.futures import ProcessPoolExecutor
from math import comb
import argparse
import numpy as np
from b44_bank import (N, TIME, TIMES, P, ROOT, FAMILIES, limits, optical,
                      novel as old_sample, motion as old_path)
OUT = ROOT/'joint'

NEW = ('bernstein','retreat','return','staggered')
TEST = range(96)
RECHECK = range(96,128)
DRAWS = 4


def scenario(j):
    if j in TEST:
        return NEW[j//24]
    if j in RECHECK:
        return FAMILIES[(j-96)//8]
    raise ValueError(j)


def design(j):
    seed = 57000000+100*j+np.random.default_rng(442000+j).permutation(N)
    mask = np.random.default_rng(4420000+j).permutation(N)<72
    return seed,mask


def lock():
    seed,common = map(np.stack,zip(*(design(j) for j in [*TEST,*RECHECK])))
    with np.load(ROOT/'design.npz') as f:
        hom = f['hom']
    with np.load(OUT/'splits.npz') as f:
        old = np.concatenate([f[k] for k in f.files])
    assert np.intersect1d(old,seed).size==0 and len(np.unique(seed))==seed.size
    assert (common.sum(1)==72).all()
    np.savez_compressed(OUT/'design.npz',seed=seed,common=common,hom=hom,times=TIMES)


def smooth(z):
    z = z.clip(0,1)
    return z**3*(10-15*z+6*z*z)


def progress(u,p):
    kind = int(p[8,0])
    k,amp,delay,brake = p[9:13]
    if kind==0:
        # Each CDF is the integral of a nonnegative Bernstein basis speed.
        # Independent weights per carrier. No initial or terminal derivative.
        mass = np.zeros_like(u)
        out = np.zeros_like(u+amp)
        for i in range(6,1,-1):
            mass += comb(6,i)*(u**i)*(1-u)**(6-i)
            if i<=5:
                out += p[13+i-2]*mass
        return out
    if kind==1:
        return -amp*smooth(u/k)+(1+amp)*smooth((u-k)/(1-k))
    if kind==2:
        return (1+amp)*smooth(u/k)-amp*smooth((u-k)/(1-k))
    if kind==3:
        return smooth((u-delay)/(1-brake-delay))
    raise ValueError(kind)


def path(times,p,perm):
    a,b,v,w,lane,skew,offset,lead = p[:8]
    t = np.asarray(times)[:,None]
    u = t.clip(0,1)
    env = 16*(u*(1-u))**2
    j = perm.argsort()
    x = a+(b[j]-a)*progress(u,p)+u*(1-u)*((1-u)*v-u*w[j])
    x += t.clip(max=0)*v+(t-1).clip(min=0)*w[j]
    x += offset*env*(1+lead*(2*u-1))
    s = u+skew*env
    y = .59*(t-.5)+lane*16*(s*(1-s))**2
    return np.stack([x,y],-1)


def sample(seed,name):
    rng = np.random.default_rng(seed)
    label = np.random.default_rng(seed+500000).integers(6)
    perm = P[label]
    kind = NEW.index(name)
    for attempt in range(5000):
        a,b = np.arange(-1,2)*.31+rng.uniform(-.035,.035,(2,3))
        v,w = rng.normal(0,.085,(2,3))
        v += rng.uniform(-.28,.38)*(b[perm.argsort()]-a)
        w += rng.uniform(-.28,.38)*(b-a[perm])
        lane = rng.permutation([-1,0,1])*rng.uniform(.145,.157)+rng.uniform(-.008,.008,3)
        skew = rng.uniform(-.075,.075,3)
        offset = rng.uniform(-.115,.115,3)
        lead = rng.uniform(-.75,.75,3)
        timing = rng.uniform(.25,.43,3) if kind==1 else rng.uniform(.54,.76,3)
        amount = rng.uniform(.045,.19,3) if kind==1 else rng.uniform(.065,.31,3)
        order = rng.permutation(3)
        delay = .115*order+rng.uniform(0,.05,3)
        brake = .112*(2-order)+rng.uniform(0,.05,3)
        weights = rng.dirichlet(np.full(4,.34),3).T
        p = np.stack([a,b,v,w,lane,skew,offset,lead,np.full(3,kind),
                      timing,amount,delay,brake,*weights])
        z = path(TIME,p,perm)
        if abs(z[...,0]).max()>.72:
            continue
        bnd = limits(z)
        d,speed,acc,forward = bnd
        if d>.12 and speed<2.6 and acc<21 and forward>0:
            return p,label,bnd,attempt
    raise ValueError((int(seed),name))


def file(j):
    return OUT/f'run{j:03d}.npz'


def build(j):
    with np.load(OUT/'design.npz') as f:
        seeds,common,hom = f['seed'][j],f['common'][j],f['hom']
    name = scenario(j)
    sample_fn,trajectory = (sample,path) if j in TEST else (old_sample,old_path)
    rows = []
    for seed in seeds:
        p,y,bounds,attempt = sample_fn(seed,name)
        rows.append((seed,y,p,bounds,attempt,*optical(seed,p,y,hom,trajectory)))
    keys = 'seed truth params bounds attempt hom vertices poly drift width centers valid frames restored'.split()
    np.savez_compressed(file(j),common=common,**dict(zip(keys,map(np.stack,zip(*rows)))))
    if j%4==3:
        print(name,j,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('phase',choices=['lock','render'])
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--overwrite',action='store_true')
    args = cli.parse_args()
    if args.phase=='lock':
        lock()
    else:
        todo = [j for j in [*TEST,*RECHECK] if args.overwrite or not file(j).exists()]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(build,todo))
