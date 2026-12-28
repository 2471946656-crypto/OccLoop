"""Identical solid disks with variable translation, turns, reversals and drift."""
import argparse
import numpy as np
from b45_bank import setup, render, extract, cv2
from b4512_bank import unit, ramp
from b4513_grid import (ROOT, TIMES, SPLITS, SHARD, V, D, A, OMEGA, SLEW,
                        bank, shards, npz)

BODY = D/2*unit(np.arange(48)*np.pi/24)
SENSOR_IDS = np.r_[np.arange(9),5:8]


def sample(seed,law):
    g = np.random.default_rng([451303,seed])
    center = g.uniform(-.055,.055,2)
    drift = g.uniform(0,.007)*unit(g.uniform(-np.pi,np.pi))
    radius = g.uniform(.090,.165)
    speed = g.uniform(.136,.150)
    phase = g.uniform(-np.pi,np.pi)
    sign = g.choice([-1,1])
    v0,turn,half = speed,4.,.54
    aspect,weight,freq,offset = 1.,1.,1.,0.
    if law=='B':
        v0 = g.uniform(.040,.100)
        turn = g.uniform(.83,1.17)
    elif law=='S':
        turn = g.uniform(-.05,.13) if g.integers(2)==0 else g.uniform(.68,1.32)
        half = .04
    elif law=='U':
        aspect = g.uniform(1.05,1.13)
        weight = g.uniform(.45,.77)
        freq = g.uniform(1.10,1.75)
        offset = g.uniform(-np.pi,np.pi)
    elif law=='X':
        turn = g.uniform(.74,1.26)
    elif law!='R':
        raise ValueError(law)
    return dict(center=center,drift=drift,radius=radius,speed=speed,phase=phase,sign=sign,
                approach=v0,turn=turn,half=half,aspect=aspect,weight=weight,
                freq=freq,offset=offset,orbit=float(g.uniform(-np.pi,np.pi)))


def bounds(p,law):
    """Analytic envelopes throughout exposure and the unobserved intervals."""
    v,r = p['speed'],p['radius']
    omega = v/r
    if law=='X':
        accel = 0.
        # max 2|z|/(1+z²)² = 9/(8 sqrt(3)).
        slew = 9/(8*np.sqrt(3))*omega**2
    elif law=='U':
        a = p['aspect']
        rate = (1-p['weight'])*p['freq']
        accel = v*rate+v*omega/a
        slew = omega*rate+(a*a-1)/a*omega**2
    else:
        dv = max((v-p['approach'])/.48,v/p['half'] if law!='R' else 0.)
        accel = np.hypot(dv,v*omega)
        slew = dv/r
    return np.array([v+np.linalg.norm(p['drift']),2*r,accel,omega,slew])


def location(p,law,t,angle=0.):
    t = np.asarray(t)
    v,r,s = p['speed'],p['radius'],p['sign']
    if law=='X':
        vec = np.stack([s*v*(t-p['turn']),np.full_like(t,r)],axis=-1)
    elif law=='U':
        w,f,offset = p['weight'],p['freq'],p['offset']
        distance = v*(w*t+(1-w)*(np.sin(f*t+offset)-np.sin(offset))/f)
        vec = r*unit(p['orbit']+s*distance/(r*p['aspect']))*[1,p['aspect']]
    else:
        v0 = p['approach']
        distance = v0*t+(v-v0)*ramp(t,.24)-2*v*ramp(t-p['turn'],p['half'])
        vec = r*unit(s*distance/r)
    phase = p['phase']+angle
    cos,sin = np.cos(phase),np.sin(phase)
    x,y = vec[...,0],vec[...,1]
    vec = np.stack([cos*x-sin*y,sin*x+cos*y],axis=-1)
    mid = p['center']+t[...,None]*p['drift']
    return mid[...,None,:]+np.stack([vec,-vec],axis=-2)


def centers(frames,hom):
    """Unlabeled, per-capture fallback for the two rasterized disks touching."""
    xy,valid = extract(frames,hom,2)
    split = np.zeros(len(xy),bool)
    for i in np.flatnonzero(~valid.any(1)):
        proposals = []
        for frame,h in zip(frames[i],hom):
            y,x = np.nonzero(frame>54)
            if len(y)<10:
                continue
            uv = np.column_stack([x,y]).astype(float)
            cloud = cv2.perspectiveTransform(uv[:,None],np.linalg.inv(h))[:,0]
            centered = cloud-cloud.mean(0)
            major = np.linalg.eigh(centered.T@centered)[1][:,-1]
            side = centered@major>0
            for _ in range(8):
                if min(side.sum(),(~side).sum())<5:
                    break
                a,b = cloud[side].mean(0),cloud[~side].mean(0)
                nearer = (cloud-(a+b)/2)@(a-b)>0
                if np.array_equal(side,nearer):
                    proposals.append(np.stack([a,b]))
                    break
                side = nearer
        if proposals:
            a = proposals[0]
            if len(proposals)==2:
                b = proposals[1]
                if (a[0]-a[1])@(b[0]-b[1])<0:
                    b = b[::-1]
                a = .5*(a+b)
            xy[i] = a[a[:,0].argsort()]
            split[i] = True
    return xy,valid,split


def carrier(seed,law,hom):
    p = sample(seed,law)
    envelope = bounds(p,law)
    v,d,a,o,k = envelope
    if not (v<=V and d>=D and o<=OMEGA):
        raise ValueError('Speed, diameter or angular rate outside design')
    if (a<=A and k<=SLEW)!=(law!='S'):
        raise ValueError('Unexpected acceleration regime')
    g = np.random.default_rng([451304,seed])
    width = g.uniform(.020,.046,9)
    jitter = g.uniform(.003,.012,(9,1))*unit(g.uniform(-np.pi,np.pi,9))
    fault = g.choice([-1,1],3)*g.uniform(.60,1.40,3)
    t = TIMES[:,None]+width[:,None]*np.array([-.5,0.,.5])
    xyz = np.concatenate([location(p,law,t),location(p,law,t[5:8],fault[:,None])])
    sensed = xyz+jitter[SENSOR_IDS,None,None]
    h,_ = setup(seed,2,True,hom)
    frames = render(seed,sensed,SENSOR_IDS,np.zeros((2,2)),h,BODY)
    recovered,valid,split = centers(frames,h)
    return dict(seed=seed,**p,envelope=envelope,width=width,jitter=jitter,fault=fault,
                actual=location(p,law,TIMES),sensed=sensed,hom=h,frames=frames,
                restored=recovered,valid=valid,split=split)


def build(split,law,j):
    section = slice(j*SHARD,(j+1)*SHARD)
    key = split+'_'+law
    with np.load(ROOT/'design.npz') as f:
        h,seeds,keep = f['hom'],f[key+'_seed'][section],f[key+'_keep'][section]
    dest = bank(split,law,j)
    if dest.exists():
        with np.load(dest) as old:
            if not np.array_equal(old['seed'],seeds) or not np.array_equal(old['keep'],keep):
                raise ValueError('Different bank already exists')
            if old['frames'].shape!=(SHARD,12,2,120,160):
                raise ValueError('Incomplete bank')
        return 'retained',dest
    rows = [carrier(int(seed),law,h) for seed in seeds]
    npz(dest,keep=keep,body=BODY,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    return 'created',dest


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split',nargs='+',choices=list(SPLITS))
    (ROOT/'bank').mkdir(exist_ok=True)
    for split in parser.parse_args().split:
        for law in SPLITS[split]:
            for j in shards(split,law):
                print(*build(split,law,j),flush=True)
