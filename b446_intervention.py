"""Controlled post-test interventions, leaving each external observation and seed intact."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from b446_bank import file,path,scenario,OUT,P,optical,TIME,limits

ROOT = OUT/'intervention'
IDS = tuple(range(24,72))
LEVELS = (1.,.5,0.)


def modified(params,j,factor):
    current = params.copy()
    if scenario(j)=='spread':
        current[12] *= factor
    elif scenario(j)=='fork':
        current[15] *= factor
    else:
        raise ValueError(j)
    return current


def evaluate(p,y):
    z = path(TIME,p,P[y])
    bounds = limits(z)
    d,v,a,f = bounds
    return bounds,(d>.12 and v<2.6 and a<21 and f>0 and abs(z[...,0]).max()<=.72)


def shard(j):
    return ROOT/f'run{j:03d}.npz'


def render(j):
    with np.load(file(j),allow_pickle=False) as f:
        original = f['frames']
        common,seed,y,params = f['common'],f['seed'],f['truth'],f['params']
        old = f['restored']
        old_bounds = f['bounds']
    with np.load(OUT/'design.npz') as f:
        h = f['hom']
    pixels,restored,bounds,legal = [],[old],[old_bounds],[np.ones(80,bool)]
    for level in LEVELS[1:]:
        images,obs,b,feasible = [],[],[],[]
        for i in range(80):
            p = modified(params[i],j,level)
            values,ok = evaluate(p,y[i])
            *_,frames,q = optical(seed[i],p,y[i],h,path)
            np.testing.assert_array_equal(original[i,:10],frames[:10])
            images.append(frames[10:])
            b.append(values)
            feasible.append(ok)
            obs.append(q)
        pixels.append(images)
        restored.append(obs)
        bounds.append(b)
        legal.append(feasible)
    np.savez_compressed(shard(j),levels=LEVELS,common=common,truth=y,seed=seed,
                        inner=np.stack(pixels),restored=np.stack(restored),
                        bounds=np.stack(bounds),feasible=np.stack(legal))
    if j%4==3:
        print('intervention',j+1,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--overwrite',action='store_true')
    args = cli.parse_args()
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as jobs:
        list(jobs.map(render,[j for j in IDS if args.overwrite or not shard(j).exists()]))
