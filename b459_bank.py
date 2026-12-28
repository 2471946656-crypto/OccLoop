"""Fresh finite-exposure carriers for two different three-shot schedules and five shots."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from b457_bank import unit,rotate,slot_code,render,extract,fill,setup
from b459_grid import D,V,ROOT,TICKS,TIMES,BLOCKS,LAWS,file


def sample(seed,law):
    rng = np.random.default_rng([45903,seed])
    center = rng.uniform(-.09,.09,2)
    direction = rng.choice([-1,1])
    phase = rng.uniform(-np.pi,np.pi)
    if law=='E':
        radius = .2225
        axes = np.array([1.,rng.uniform(1.015,1.05)])
        rate = rng.uniform(.57,.64)
        amp = rng.uniform(.005,.009,3)
        omega = rng.uniform(.75,2.1,3)
        offset = rng.uniform(0.,2*np.pi,3)
        assert 2*radius*np.sin(np.pi/3-np.max(amp))>D
    else:
        radius = D/np.sqrt(3)
        axes = np.ones(2)
        rate = rng.uniform(.985,1.)*V/radius
        amp,omega,offset = np.zeros((3,3))
    assert radius*axes.max()*(rate+np.max(amp*omega))<=V
    return dict(center=center,direction=direction,phase=phase,radius=radius,axes=axes,
                rate=rate,amp=amp,omega=omega,offset=offset)


def path(q,time):
    t = np.asarray(time)[...,None]
    angle = (q['phase']+q['direction']*q['rate']*t+np.arange(3)*(2*np.pi/3)+
             q['amp']*np.sin(q['omega']*t+q['offset']))
    return q['center']+q['radius']*q['axes']*unit(angle)


def carrier(seed,law,hom):
    q = sample(seed,law)
    rng = np.random.default_rng([45904,seed])
    width = rng.uniform(.02,.046,len(TIMES))
    raw_delay = rng.uniform(.30,.45)
    delay = np.zeros(len(TIMES))
    if law=='U':
        delay[1:-1] = raw_delay
    actual = path(q,TIMES)
    shutter = (TIMES-delay)[:,None]+width[:,None]*np.array([-.5,0.,.5])
    # Unknown planar registration offset, common to both cameras but renewed per time.
    jitter = (rng.uniform(.003,.012,(len(TIMES),1))*unit(rng.uniform(-np.pi,np.pi,len(TIMES))))
    original = path(q,shutter)
    changed = original.copy()
    fault = rng.choice([-1,1])*rng.uniform(.7,1.4)
    changed[1:-1] = q['center']+rotate(original[1:-1]-q['center'],fault)
    sensed = np.stack([original,changed])+jitter[None,:,None,None]
    h,poly = setup(seed,3,True,hom)
    frames = render(seed,sensed.reshape(-1,3,3,2),np.tile(TICKS,2),np.zeros((2,2)),h,poly)
    centers,valid = extract(frames,h,3)
    restored = fill(centers,frames,h).reshape(2,len(TICKS),3,2)
    truth = slot_code(restored[0],actual)
    return dict(seed=seed,**q,actual=actual,observed=sensed,truth=truth,delay=delay,width=width,
                fault=fault,jitter=jitter,hom=h,vertices=len(poly),poly=np.resize(poly,(24,2)),
                frames=frames.reshape(2,len(TICKS),2,120,160),restored=restored,
                valid=valid.reshape(2,len(TICKS),2))


def build(arg):
    law,j = arg
    with np.load(ROOT/'design.npz') as f:
        h,seeds,mask = f['hom'],f[law+'_seed'][j],f[law+'_keep'][j]
    rows = [carrier(int(s),law,h) for s in seeds]
    np.savez_compressed(file(law,j),keep=mask,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    return law,j


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=1)
    cfg = p.parse_args()
    items = [(law,j) for law in LAWS for j in range(BLOCKS)]
    if cfg.workers==1:
        for result in map(build,items):
            print(*result,flush=True)
    else:
        with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
            for result in pool.map(build,items):
                print(*result,flush=True)
