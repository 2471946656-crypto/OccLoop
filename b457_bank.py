"""New finite-exposure image carriers. Rendering never calls an identity decoder."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from b45_bank import render,setup,extract
from b422_bank import fill
from b457_grid import STAMP,TICKS,LAW,BLOCKS,D,V,P,ROOT,file


def unit(a):
    return np.stack([np.cos(a),np.sin(a)],axis=-1)


def rotate(x,angle):
    return x*np.cos(angle)+np.stack([-x[...,1],x[...,0]],axis=-1)*np.sin(angle)


def draw(seed,law):
    rng = np.random.default_rng([45703,seed])
    center = rng.uniform(-.08,.08,2)
    phase = rng.uniform(-np.pi,np.pi)
    direction = rng.choice([-1,1])
    radius = np.full(3,D/np.sqrt(3))
    rate = rng.uniform(.985,1.)*V/radius[0]
    amp,omega,start = np.zeros((3,3))
    if law=='X':
        rate = np.pi/4.5
    elif law=='I':
        radius = rng.uniform(.235,.26,3)
        rate = rng.uniform(.50,.535)
        amp = rng.uniform(.01,.039,3)
        omega = rng.uniform(.7,1.7,3)
        start = rng.uniform(-np.pi,np.pi,3)
    assert np.max(radius*(rate+amp*omega))<=V
    if law=='I':
        assert 2*min(radius)*np.sin(np.pi/3-max(amp))>D
    return dict(center=center,phase=phase,direction=direction,radius=radius,
                rate=rate,amp=amp,omega=omega,start=start)


def path(params,law,t,sign):
    q = params
    t = np.asarray(t)[...,None]
    u = (t-.15).clip(0.,1.5) if law=='X' else t
    angle = (q['phase']+np.arange(3)*(2*np.pi/3)+sign*q['rate']*u+
             q['amp']*np.sin(t*q['omega']+q['start']))
    return q['center']+q['radius'][:,None]*unit(angle)


def slot_code(x,a):
    if not np.isfinite(x[[0,-1]]).all():
        return -1
    ids = []
    for k in (0,-1):
        dist = np.square(x[k,None]-a[k,P]).sum((1,2))
        ids.append(P[dist.argmin()])
    y = ids[0].argsort()[ids[1]]
    return int(np.flatnonzero((P==y).all(1))[0])


def carrier(seed,law,hom):
    q = draw(seed,law)
    rng = np.random.default_rng([45704,seed])
    width = rng.uniform(.020,.046,len(TICKS))
    shutter = STAMP[:,None]+width[:,None]*np.array([-.5,0.,.5])
    signs = [1,-1] if law=='X' else [q['direction']]
    actual = np.stack([path(q,law,STAMP,sign) for sign in signs])
    variants = [path(q,law,shutter,sign) for sign in signs]
    if law!='X':
        clean = variants[0]
        ghost = clean.copy()
        spin = clean.copy()
        missing = int(rng.integers(3))
        angle = rng.choice([-1,1])*rng.uniform(.70,1.40)
        for i in range(1,len(TICKS)-1):
            others = np.delete(clean[i],missing,axis=1)
            for _ in range(5000):
                point = q['center']+rng.uniform(.05,.32)*unit(rng.uniform(-np.pi,np.pi))
                if (np.linalg.norm(others-point,axis=2).min()>=.17 and
                        np.linalg.norm(clean[i,:,missing]-point,axis=1).min()>=.15):
                    break
            else:
                raise ValueError('no legal ghost')
            ghost[i,:,missing] = point
            spin[i] = q['center']+rotate(clean[i]-q['center'],angle)
        variants.extend([ghost,spin])
    variants = np.stack(variants)
    drift = rng.uniform(-.004,.004,2)
    twist = q['direction']*rng.uniform(.32,.48) if law=='G' else 0.
    # Whole field rotates gradually in G. Observations share the same nominal calibration.
    phase_error = (twist*STAMP/1.8)[None,:,None,None,None]
    sensed = rotate(variants,phase_error)+(STAMP/1.8)[None,:,None,None,None]*drift
    h,poly = setup(seed,3,True,hom)
    raw = render(seed,sensed.reshape(-1,3,3,2),np.tile(TICKS,len(sensed)),
                 np.zeros((2,2)),h,poly)
    measured,valid = extract(raw,h,3)
    z = fill(measured,raw,h).reshape(len(sensed),len(TICKS),3,2)
    # Reference ordering comes only from the boundary detections, never from interior points.
    ids = [slot_code(z[i],a) for i,a in enumerate(actual)]
    ideal = [slot_code(z[i],rotate(a,(twist*STAMP/1.8)[:,None,None])) for i,a in enumerate(actual)]
    assert ids==ideal
    return dict(seed=seed,**q,actual=actual,observed=sensed,truth=ids,drift=drift,twist=twist,
                hom=h,poly=np.resize(poly,(24,2)),vertices=len(poly),width=width,restored=z,
                frames=raw.reshape(len(sensed),len(TICKS),*raw.shape[1:]),
                valid=valid.reshape(len(sensed),len(TICKS),2))


def build(arg):
    law,j = arg
    with np.load(ROOT/'design.npz') as f:
        h,seeds,keep = f['hom'],f[law+'_seed'][j],f[law+'_keep'][j]
    rows = [carrier(int(seed),law,h) for seed in seeds]
    arrays = {key:np.stack([row[key] for row in rows]) for key in rows[0]}
    np.savez_compressed(file(law,j),keep=keep,**arrays)
    return law,j


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=1)
    a = parser.parse_args()
    items = [(name,j) for name in LAW for j in range(BLOCKS)]
    if a.workers==1:
        for result in map(build,items):
            print(*result,flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for result in pool.map(build,items):
                print(*result,flush=True)
