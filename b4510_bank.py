"""Extend the existing U record at four timestamps and render a fresh delayed cohort."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from b459_bank import path,sample,rotate,unit,slot_code,render,setup,extract,fill
from b459_grid import TICKS as OLD
from b4510_grid import ROOT,TICKS,LAWS,BLOCKS,file,oldfile


def carrier(law,seed,hom,old=None):
    q = sample(seed,'C' if law=='U' else 'E')
    rng = np.random.default_rng([451003,seed])
    times = TICKS/10
    width = rng.uniform(.02,.046,len(times))
    jitter = rng.uniform(.003,.012,(len(times),1))*unit(rng.uniform(-np.pi,np.pi,len(times)))
    lag = rng.uniform(.30,.45)
    fault = rng.choice([-1,1])*rng.uniform(.70,1.40)
    if old is not None:
        _,new,prev = np.intersect1d(TICKS,OLD,return_indices=True)
        width[new] = old['width'][prev]
        jitter[new] = old['jitter'][prev]
        lag = float(old['delay'][1])
        fault = float(old['fault'])
    actual = times.copy()
    actual[1:-1] -= lag
    true = path(q,actual)
    shutter = actual[:,None]+width[:,None]*np.array([-.5,0.,.5])
    clean = path(q,shutter)
    corrupt = clean.copy()
    corrupt[1:-1] = q['center']+rotate(clean[1:-1]-q['center'],fault)
    sensed = np.stack([clean,corrupt])+jitter[None,:,None,None]
    h,poly = setup(seed,3,True,hom)
    raw = render(seed,sensed.reshape(-1,3,3,2),np.tile(TICKS,2),np.zeros((2,2)),h,poly)
    centers,valid = extract(raw,h,3)
    z = fill(centers,raw,h).reshape(2,len(times),3,2)
    frames = raw.reshape(2,len(times),2,120,160)
    label = slot_code(z[0],true)
    if old is not None:
        np.testing.assert_array_equal(frames[:,new],old['frames'][:,prev])
        np.testing.assert_array_equal(z[:,new],old['restored'][:,prev])
        assert label==old['truth']
    return dict(seed=seed,**q,actual=true,observed=sensed,truth=label,lag=lag,width=width,
                fault=fault,jitter=jitter,hom=h,vertices=len(poly),poly=np.resize(poly,(24,2)),
                frames=frames,restored=z,valid=valid.reshape(2,len(times),2))


def build(job):
    law,j = job
    with np.load(ROOT/'design.npz') as f:
        h,seeds,mask = f['hom'],f[law+'_seed'][j],f[law+'_keep'][j]
    prior = [None]*20
    if law=='U':
        with np.load(oldfile('U',j)) as f:
            bank = {k:f[k] for k in f.files}
        prior = [{k:x[i] for k,x in bank.items()} for i in range(20)]
    rows = [carrier(law,int(seed),h,a) for seed,a in zip(seeds,prior)]
    np.savez_compressed(file(law,j),keep=mask,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    return law,j


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=1)
    args = p.parse_args()
    jobs = [(law,j) for law in LAWS for j in range(BLOCKS)]
    if args.workers==1:
        for item in map(build,jobs):
            print(*item,flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for item in pool.map(build,jobs):
                print(*item,flush=True)
