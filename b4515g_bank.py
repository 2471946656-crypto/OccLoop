"""New B45.15g images and two conditional outputs for every frozen method."""
from pathlib import Path
import json
import sys
import numpy as np
from b4515_grid import N, SHARD, TIMES, PREVIOUS, FROZEN, masks, models, digest, npz, save
from b4515_bank import capture as old_capture
from b4514_bank import sample, setup, unit, ramp, integrate
from b4514_grid import TAPS, pack
from b4515c_potential import FIELDS
from b4515e_fit import previous, read_pair, ORIGINAL, ROOT as E
from b4515f_bank import predict as old_predict, PRIOR as EARLIER, ROOT as F
from b4515g_policy import METHODS, ARMS, PARENTS, expand, EPS

ROOT = Path('b45/turncount')
LAWS = 'TQRJLBUSXW'
PRIOR = (*EARLIER,F)
PAIR = 'fbfd9f987d9a1935bf8b73b24fc514e2d60d569356cd3eaabc60c1b9c6bfddbd'



def capture(seed,law,slot,base):
    if law!='W':
        return old_capture(seed,law,slot,base)
    if slot not in range(4):
        raise ValueError('Bad position slot')
    g=np.random.default_rng([451571,seed])
    p=sample(seed,'R')
    r=g.uniform(.090,.105)
    v=p['speed']
    turn=g.uniform(.10,.70)
    back=g.uniform(1.,1.70)
    half=.04
    rate=v/r
    envelope=np.array([v+np.linalg.norm(p['drift']),2*r,np.hypot(v/half,v*rate),rate,rate/half])
    assert envelope[0]<=.16 and envelope[1]>=.14 and envelope[3]<=1.70
    rotation=np.zeros((1,9))
    if slot:
        rotation[0,4+slot]=g.choice([-1.,1.])*g.uniform(.60,1.40)
    rng=np.random.default_rng([451405,seed])
    width=rng.uniform(.020,.044,9)
    jitter=rng.uniform(.003,.012,(9,1))*unit(rng.uniform(-np.pi,np.pi,9))
    polarity=rng.choice([-1,1],9)
    t=TIMES[:,None]+width[:,None]*TAPS/8
    z=rate*(t-2*ramp(t-turn,half)+2*ramp(t-back,half))
    phase=p['phase']+p['sign']*z
    mid=p['center']+t[...,None]*p['drift']
    def body(shift):
        dx=r*unit(phase+shift)
        return (mid[...,None,:]+np.stack([dx,-dx],axis=2))[None]
    genuine=body(0.)
    sensed=body(rotation[0,:,None])+jitter[None,:,None,None]
    actual=genuine[:,:,4]
    target=((phase[:,-1]-phase[:,0])/width)[None]
    h,_=setup(seed,2,True,base)
    opposite=sensed.copy()
    opposite[:,5:]=sensed[:,5:,::-1]
    fields=np.concatenate([sensed,opposite])
    images=integrate(seed,h,fields,polarity,False)[1].reshape(2,1,9,2,120,160)
    np.testing.assert_array_equal(images[0,:,:5],images[1,:,:5])
    params=[r,p['phase'],v,p['sign'],turn,back,half,*p['center'],*p['drift']]
    return dict(seed=seed,slot=slot,hom=h,rotation=rotation,parameters=params,envelope=envelope,
                actual=actual,target=target,width=width,jitter=jitter,polarity=polarity,**pack(images))


def design():
    models()
    with np.load(PREVIOUS/'design.npz') as f:
        v = dict(hom=f['hom'], time=TIMES, taps=f['taps'], mass=f['mass'][1])
    for j,law in enumerate(LAWS):
        def perm(k):
            return np.stack([np.random.default_rng([451570,j,k,b]).permutation(20) for b in range(N//20)])
        v[law+'_seed'] = (1459000000+j*100000+100*np.arange(N//20)[:,None]+perm(0)).ravel()
        v[law+'_keep'] = perm(1).ravel()<18
        v[law+'_slot'] = np.full(N,-1) if law in 'TQ' else perm(2).ravel()%4
        v[law+'_patterns'] = masks(law)
    ids=np.concatenate([v[k+'_seed'] for k in LAWS])
    assert len(np.unique(ids))==6400 and SHARD==80 and N==640
    for root in PRIOR:
        with np.load(root/'design.npz') as f:
            for key in f:
                if 'seed' in key.lower() and np.intersect1d(ids,f[key]).size:
                    raise ValueError('Historical overlap',root,key)
    return v


def checked():
    v=design()
    with np.load(ROOT/'design.npz') as z:
        assert set(v)==set(z)
        for k in v:
            np.testing.assert_array_equal(v[k],z[k])
    return v


def shard(law,j):
    return ROOT/'bank'/f'{law}_{j:02d}.npz'


def observations(law,j,grid):
    path=shard(law,j)
    sl=slice(j*SHARD,(j+1)*SHARD)
    z={k:grid[law+'_'+k][sl] for k in ('seed','keep','slot')}
    if not path.exists():
        batch=[capture(int(i),law,int(k),grid['hom']) for i,k in zip(z['seed'],z['slot'])]
        arrays={k:(np.concatenate if k in ('pixels','index') else np.stack)([x[k] for x in batch])
                for k in batch[0]}
        npz(path,keep=z['keep'],**arrays)
    with np.load(path) as f:
        for k in z:
            np.testing.assert_array_equal(f[k],z[k])
        assert len(f['pixels'])==len(f['index'])==int(f['counts'].sum())
        return {k:f[k] for k in FIELDS}


def predict(raw,patterns,parameters):
    d=old_predict(raw,patterns,parameters)
    extra=expand(d)
    if d['address'].shape[-1]==2:
        for v in extra.values():
            np.testing.assert_array_equal(v,v[:,::-1,::-1])
    d.update(extra)
    return d


def freeze():
    if (ROOT/'bound.json').exists():
        raise FileExistsError('Bound bank')
    g=checked()
    assert digest(E/'model.json')==PAIR
    params=read_pair(),previous(),models()
    (ROOT/'bank').mkdir(exist_ok=True)
    files=[ROOT/'design.npz']
    for law in LAWS:
        path=ROOT/f'{law}_potential.npz'
        rows=[]
        for j in range(N//SHARD):
            raw=observations(law,j,g)
            if not path.exists():
                rows.append(predict(raw,g[law+'_patterns'],params))
            files.append(shard(law,j))
        if rows:
            npz(path,**{k:np.concatenate([v[k] for v in rows]) for k in rows[0]})
        with np.load(path) as f:
            assert f['policies'].shape==(N,len(g[law+'_patterns']),2 if law in 'TQ' else 1,len(METHODS),2)
        del rows
        files.append(path)
        print(law, N, flush=True)
    save(ROOT/'bound.json',dict(meter=FROZEN, pair=PAIR, gate=ORIGINAL, methods=METHODS,
         parents=PARENTS, arms=ARMS, tolerance=EPS,
         sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files}))


def verify():
    bound=json.loads((ROOT/'bound.json').read_bytes())
    assert bound['meter']==FROZEN and bound['pair']==PAIR and bound['gate']==ORIGINAL
    assert bound['methods']==METHODS and bound['parents']==PARENTS and bound['arms']==ARMS
    assert len(bound['sha256'])==91 and bound['tolerance']==EPS
    for k,h in bound['sha256'].items():
        assert digest(ROOT/k)==h
    return digest(ROOT/'bound.json')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if sys.argv[1:]==['design']:
        path=ROOT/'design.npz'
        if not path.exists():
            npz(path,**design())
        checked()
        print(digest(path))
    elif sys.argv[1:]==['freeze']:
        freeze()
        print(verify())
    else:
        raise SystemExit('Use design or freeze')
