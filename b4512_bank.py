"""Fresh V003 stereo carrier bank. Alternatives share the clean exposure field."""
import numpy as np
from b45_bank import setup, render, extract
from b4512_grid import TIMES, ROOT, BLOCKS, LAWS, file


def unit(theta):
    return np.stack([np.cos(theta),np.sin(theta)],axis=-1)


def ramp(t, half=.1):
    return np.where(t<=-half,0.,np.where(t>=half,t,(t+half)**2/(4*half)))


def sample(seed,law):
    rng = np.random.default_rng([451203,seed])
    center = rng.uniform(-.08,.08,2)
    radius = rng.uniform(.083,.18)
    phase,sign = rng.uniform(-np.pi,np.pi), rng.choice([-1,1])
    peak = rng.uniform(.14,.16)
    approach,turn = (peak,3.) if law=='R' else (rng.uniform(.04,.10),rng.uniform(.76,1.24))
    return dict(center=center,radius=radius,phase=phase,sign=sign,peak=peak,
                approach=approach,turn=turn)


def trajectory(q,t,angle=0.):
    v,v0,s = q['peak'],q['approach'],q['turn']
    distance = v0*t+(v-v0)*ramp(t)-2*v*ramp(t-s)
    theta = q['phase']+q['sign']*distance/q['radius']+angle
    vec = q['radius']*unit(theta)
    return q['center']+np.stack([vec,-vec],axis=-2)


def carrier(seed,law,hom):
    q = sample(seed,law)
    rng = np.random.default_rng([451204,seed])
    width = rng.uniform(.020,.046,len(TIMES))
    jitter = (rng.uniform(.003,.012,(len(TIMES),1)) *
              unit(rng.uniform(-np.pi,np.pi,len(TIMES))))
    fault = rng.choice([-1,1],3)*rng.uniform(.60,1.40,3)
    shutter = TIMES[:,None]+width[:,None]*np.array([-.5,0,.5])
    actual = trajectory(q,TIMES)
    ids = np.r_[np.arange(9),5:8]
    positions = np.concatenate([trajectory(q,shutter),
                                trajectory(q,shutter[5:8],fault[:,None])])
    sensed = positions+jitter[ids,None,None,:]
    h,poly = setup(seed,2,True,hom)
    # No b45 camera drift here. ids only select matched sensor noise.
    frames = render(seed,sensed,ids,np.zeros((2,2)),h,poly)
    centers,valid = extract(frames,h,2)
    return dict(seed=seed,**q,actual=actual,sensed=sensed,width=width,jitter=jitter,
                fault=fault,hom=h,vertices=len(poly),poly=np.resize(poly,(24,2)),
                frames=frames,restored=centers,valid=valid)


def build(law,j):
    with np.load(ROOT/'design.npz') as f:
        h,seeds,keep = f['hom'], f[law+'_seed'][j], f[law+'_keep'][j]
    rows = [carrier(int(seed),law,h) for seed in seeds]
    dest = file(law,j)
    np.savez_compressed(dest,keep=keep,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    return dest,dest.stat().st_size


if __name__=='__main__':
    (ROOT/'bank').mkdir(exist_ok=True)
    for law in LAWS:
        for j in range(BLOCKS):
            print(*build(law,j),flush=True)
