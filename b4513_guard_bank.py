"""B45.13 supplemental inputs. Start from the published development bank only."""
import argparse
import numpy as np
from b4513_grid import ROOT as MAIN,CASES,SHARD,TIMES,SELECT,ERROR,D,V,npz
from b4513_bank import (BODY,SENSOR_IDS,sample,carrier,ramp,unit,setup,render,centers)

ROOT = MAIN/'guard'
LAWS = 'RBUXSJL'
PHASES = (('fit','S',16),('select','S',8))+tuple(('test',s,12 if s=='L' else 32) for s in LAWS)


def schedule():
    with np.load(MAIN/'design.npz') as d:
        out = dict(hom=d['hom'],times=TIMES,select=SELECT,cases=CASES,limits=[V,D,ERROR])
        old = np.concatenate([d[k] for k in d.files if k.endswith('_seed')])
    all_seeds = [old]
    for index,(split,law,n) in enumerate(PHASES):
        key = split+'_'+law
        seed,keep = [],[]
        for j in range(n):
            seed.append(95800000+index*100000+100*j+
                        np.random.default_rng([451311,index,j]).permutation(20))
            keep.append(np.random.default_rng([451312,index,j]).permutation(20)<
                        (18 if split=='test' else 20))
        out[key+'_seed'] = np.concatenate(seed)
        out[key+'_keep'] = np.concatenate(keep)
        all_seeds.append(out[key+'_seed'])
    assert len(np.unique(np.concatenate(all_seeds)))==sum(map(len,all_seeds))
    return out


def path(split,law,j):
    return ROOT/'bank'/f'{split}_{law}_{j:02d}.npz'


def count(split,law):
    return next(n//4 for s,k,n in PHASES if (s,k)==(split,law))


def special(seed,law,hom):
    p = sample(seed,'R')
    g = np.random.default_rng([451313,seed])
    if law=='L':
        p.update(radius=.094,drift=np.zeros(2),speed=.094*1.69,approach=.094*1.69,
                 turn=0.,half=.004)
        post = p['speed']
    elif law=='J':
        p.update(turn=g.uniform(.04,1.83),half=g.uniform(.045,.115))
        post = g.uniform(.055,.135)
    else:
        raise ValueError(law)
    p['outgoing'] = post
    r,v = p['radius'],p['speed']
    def point(t,angle=0.):
        arc = v*t-(v+post)*ramp(t-p['turn'],p['half'])
        vec = r*unit(p['phase']+p['sign']*arc/r+angle)
        mid = p['center']+t[...,None]*p['drift']
        return mid[...,None,:]+np.stack([vec,-vec],axis=-2)
    a = (v+post)/(2*p['half'])
    envelope = [v+np.linalg.norm(p['drift']),2*r,np.hypot(a,v*v/r),v/r,a/r]
    assert envelope[0]<=V and envelope[1]>=D and v/r<=1.70 and a>.40 and a/r>3.20
    g = np.random.default_rng([451304,seed])
    width = g.uniform(.020,.046,9)
    jitter = g.uniform(.003,.012,(9,1))*unit(g.uniform(-np.pi,np.pi,9))
    fault = g.choice([-1,1],3)*g.uniform(.60,1.40,3)
    t = TIMES[:,None]+width[:,None]*[-.5,0,.5]
    sensed = np.concatenate([point(t),point(t[5:8],fault[:,None])])+jitter[SENSOR_IDS,None,None]
    h,_ = setup(seed,2,True,hom)
    frames = render(seed,sensed,SENSOR_IDS,np.zeros((2,2)),h,BODY)
    recovered,valid,split = centers(frames,h)
    return dict(seed=seed,**p,envelope=envelope,width=width,jitter=jitter,fault=fault,
                actual=point(TIMES),sensed=sensed,hom=h,frames=frames,restored=recovered,
                valid=valid,split=split)


def build(split,law,j):
    key = split+'_'+law
    use = slice(j*SHARD,(j+1)*SHARD)
    with np.load(ROOT/'design.npz') as f:
        h,seeds,mask = f['hom'],f[key+'_seed'][use],f[key+'_keep'][use]
    dest = path(split,law,j)
    if dest.exists():
        with np.load(dest) as f:
            assert np.array_equal(f['seed'],seeds) and np.array_equal(f['keep'],mask)
            assert f['frames'].shape==(SHARD,12,2,120,160)
        return 'retained',dest
    build_one = special if law in 'JL' else carrier
    rows = [build_one(int(seed),law,h) for seed in seeds]
    npz(dest,keep=mask,body=BODY,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    return 'created',dest


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task',choices=['design','develop','test'])
    task = parser.parse_args().task
    ROOT.mkdir(exist_ok=True)
    if task=='design':
        npz(ROOT/'design.npz',**schedule())
    else:
        (ROOT/'bank').mkdir(exist_ok=True)
        for split,law,n in PHASES:
            if (split=='test')==(task=='test'):
                for j in range(n//4):
                    print(*build(split,law,j),flush=True)
