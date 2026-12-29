"""B45.15h exact same-time twins, sensor bank and frozen causal decisions."""
import sys
import numpy as np
from b4514_bank import setup, unit, integrate
from b4514_grid import TAPS, pack
from b4515_grid import models, FROZEN, PREVIOUS, npz, save
from b4515e_fit import read_pair, previous, ORIGINAL, ROOT as E
from b4515g_bank import ROOT as G, PRIOR, PAIR
from b4515h_policy import PIXELS, METHODS, controller, select_camera, decode
from b4515h_spec import (ROOT,LAWS,N,SHARD,ALL,SELECT,INDEX,CONTROLLERS,DELTA,H,RATE,
                         grid,shard,digest,load)

HISTORY=(*PRIOR,G)


def design():
    models()
    def perm(k):
        return np.stack([np.random.default_rng([451580,k,b]).permutation(20) for b in range(N//20)])
    with np.load(PREVIOUS/'design.npz') as f:
        g=dict(hom=f['hom'],stamps=ALL,select=SELECT,taps=TAPS)
    g['seed']=(1461000000+100*np.arange(N//20)[:,None]+perm(0)).ravel()
    g['keep']=perm(1).ravel()<18
    for source in HISTORY:
        with np.load(source/'design.npz') as f:
            for field in f:
                if 'seed' in field.lower() and np.intersect1d(f[field],g['seed']).size:
                    raise ValueError('ID reuse',source,field)
    return g


def checked():
    v=design()
    g=grid()
    assert set(v)==set(g)
    for k in v:
        np.testing.assert_array_equal(g[k],v[k])
    return g


def params():
    assert digest(E/'model.json')==PAIR
    return read_pair(),previous(),models()


def primitive(x):
    """Integral of a speed rising from zero to one in H seconds."""
    return np.clip(x,0,H)**2/(2*H)+np.maximum(x-H,0.)


def pulse(t,l,r):
    return primitive(t-l-DELTA)-primitive(t-r+DELTA+H)


def phases(t,law,u,v):
    """Common and opposite angular displacements and the apparent fault shift."""
    if law not in LAWS:
        raise ValueError('Unknown condition')
    early=law=='E'
    a=0. if early else 1.
    b=.75 if early else 1.25
    pre=-u*primitive(-DELTA-t)
    if law=='D':
        pre=u*(primitive(1-DELTA)-primitive(1-DELTA-t))
    elif law=='Z':
        pre=pre+u*pulse(t,0,1)
    same=pre+v*primitive(t-(a+1)-DELTA)
    split=RATE*(pulse(t,a,b)+pulse(t,b,a+1))
    return same,split


def bodies(t,law,parameters,rotation):
    r,phi,sgn,first,u,v,mx,my,dx,dy=parameters
    common,apart=phases(t,law,u,v)
    code=np.array([first,-first])[:,None,None]
    angle=phi+sgn*(common[None]+apart[None]*code)+rotation[:,:,None]
    step=r*unit(angle)
    center=np.array([mx,my])+t[...,None]*np.array([dx,dy])
    return center[None,:,:,None,:]+np.stack([step,-step],axis=-2),angle


def capture(seed,law,base):
    rng=np.random.default_rng([451581,seed])
    r=rng.uniform(.09,.093)
    phi=rng.uniform(-np.pi,np.pi)
    sgn,first=rng.choice([-1,1],2)
    u=rng.uniform(.80,1.10)
    v=rng.uniform(.65,1.05)
    center=rng.uniform(-.055,.055,2)
    drift=rng.uniform(0,.002)*unit(rng.uniform(-np.pi,np.pi))
    parameters=np.asarray([r,phi,sgn,first,u,v,*center,*drift])
    envelope=np.array([r*RATE+np.linalg.norm(drift),2*r,r*np.hypot(RATE/H,RATE**2),RATE,RATE/H])
    assert envelope[0]<=.16 and envelope[1]>=.14 and RATE<=1.70
    sensor=np.random.default_rng([451405,seed])
    width=sensor.uniform(.020,.022,9)[INDEX]
    jitter=(sensor.uniform(.003,.012,(9,1))*unit(sensor.uniform(-np.pi,np.pi,9)))[INDEX]
    polarity=sensor.choice([-1,1],9)[INDEX]
    hom,_=setup(seed,2,True,base)
    t=ALL[:,None]+width[:,None]*TAPS/8
    rotation=np.zeros((2,len(ALL)))
    slot=5 if law=='E' else 7
    offset=0. if law=='E' else 1.
    peak=RATE*((.75 if law=='E' else .25)-2*DELTA-H)
    rotation[:,slot]=sgn*(offset-np.array([first,-first])*peak)
    assert np.all((abs(rotation[:,slot])>=.6)&(abs(rotation[:,slot])<=1.4))
    actual,angle=bodies(t,law,parameters,np.zeros_like(rotation))
    changed,_=bodies(t,law,parameters,rotation)
    sensed=changed+jitter[None,:,None,None]
    target=(angle[:,:,-1]-angle[:,:,0])/width
    # Use identical exposure and noise seeds for the exchanged slot. Never merge its alternatives.
    images=np.empty((2,len(ALL),2,120,160),'u1')
    ids=np.tile(np.arange(9),(3,1))
    ids[:,6]=[6,9,10]
    sources=np.concatenate([sensed[:,s] for s in ids])
    frames=integrate(seed,hom,sources,polarity[:9],False)[1].reshape(3,2,9,2,120,160)
    for j,slot_id in enumerate((6,9,10)):
        image=frames[j]
        if not j:
            images[:,:9]=image
        else:
            keep=np.arange(9)!=6
            np.testing.assert_array_equal(image[:,keep],images[:,:9][:,keep])
            images[:,slot_id]=image[:,6]
    return dict(seed=seed,parameters=parameters,envelope=envelope,actual=actual[:,:,4],
                target=target,rotation=rotation,hom=hom,polarity=polarity,width=width,jitter=jitter,
                **pack(images))


def stack(batch):
    return {key:(np.concatenate if key in ('index','pixels') else np.stack)([row[key] for row in batch])
            for key in batch[0]}


def predict(bank,weights):
    n,w=bank['counts'].shape[:2]
    # Routing is decided from prefix images before the future clocks are decoded.
    prefix=select_camera(bank,np.r_[np.arange(5),4,4,4,4])
    r,c=controller(prefix,weights[2][0]['meter'])
    out=dict(speeds=r.reshape(n,w,-1),choices=c.reshape(n,w,-1))
    parts=[]
    for indices in SELECT:
        data=decode(select_camera(bank,indices),ALL[indices],weights)
        parts.append({key:v.reshape(n,w,*v.shape[1:]) for key,v in data.items()})
    out.update({key:np.stack([q[key] for q in parts],axis=1) for key in parts[0]})
    assert out['policies'].shape==(n,3,w,len(METHODS),2)
    return out


def freeze():
    if (ROOT/'bound.json').exists():
        raise FileExistsError('Frozen bank')
    g=checked()
    weights=params()
    files=[ROOT/'design.npz']
    (ROOT/'bank').mkdir(exist_ok=True)
    for k in LAWS:
        result=ROOT/(k+'_potential.npz')
        arrays=[]
        for j in range(N//SHARD):
            p=shard(k,j)
            use=slice(SHARD*j,SHARD*(j+1))
            ids=g['seed'][use]
            if not p.exists():
                data=stack([capture(int(seed),k,g['hom']) for seed in ids])
                npz(p,keep=g['keep'][use],**data)
                del data
            with np.load(p) as f:
                np.testing.assert_array_equal(ids,f['seed'])
                np.testing.assert_array_equal(g['keep'][use],f['keep'])
                assert f['counts'].shape==(SHARD,2,11,2)
                assert f['counts'].sum()==len(f['index'])==len(f['pixels'])
                if not result.exists():
                    arrays.append(predict({key:f[key] for key in PIXELS},weights))
            files.append(p)
        if arrays:
            npz(result,**{key:np.concatenate([p[key] for p in arrays]) for key in arrays[0]})
        with np.load(result) as f:
            assert f['policies'].shape==(N,3,2,len(METHODS),2)
        del arrays
        print(k,N,flush=True)
        files.append(result)
    save(ROOT/'bound.json',dict(meter=FROZEN,gate=ORIGINAL,pair=PAIR,methods=METHODS,clocks=CONTROLLERS,
        threshold=.4,sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files}))


def verify():
    info=load(ROOT/'bound.json')
    assert info['meter']==FROZEN and info['gate']==ORIGINAL and info['pair']==PAIR
    assert info['methods']==METHODS and info['clocks']==CONTROLLERS and info['threshold']==.4
    assert len(info['sha256'])==52
    for key,expected in info['sha256'].items():
        assert digest(ROOT/key)==expected
    return digest(ROOT/'bound.json')


if __name__=='__main__':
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
