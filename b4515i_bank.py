"""B45.15i calibrate only on new prefixes, then lock the held-out camera bank and answers."""
import sys
import numpy as np
from b4514_bank import setup, unit, integrate
from b4514_grid import TAPS, pack
from b4515_grid import models, FROZEN, PREVIOUS, npz, save
from b4515e_fit import ORIGINAL
from b4515g_bank import PAIR
from b4515h_bank import (HISTORY as PREV, ROOT as LAST, phases as initial,
                         stack, params, predict as previous, PIXELS, METHODS)
from b4515i_policy import observations, calibrate, diagnostics
from b4515i_spec import (ROOT,DEV,LAWS,N,SHARD,ALL,SELECT,INDEX,CONTROLLERS,DELTA,H,RATE,
                         bank,digest,load)

HISTORY=(*PREV,LAST)
CAL=ROOT/'calibration.json'
BOUND=ROOT/'bound.json'


def design():
    models()
    def perm(k,n):
        return np.stack([np.random.default_rng([451590,k,b]).permutation(20) for b in range(n//20)])
    with np.load(PREVIOUS/'design.npz') as f:
        g=dict(hom=f['hom'],stamps=ALL,select=SELECT,taps=TAPS)
    g['development_seed']=(1462000000+100*np.arange(DEV//20)[:,None]+perm(0,DEV)).ravel()
    g['seed']=(1462200000+100*np.arange(N//20)[:,None]+perm(1,N)).ravel()
    g['keep']=perm(2,N).ravel()<18
    all_ids=np.r_[g['development_seed'],g['seed']]
    assert len(np.unique(all_ids))==DEV+N and (g['keep'].reshape(-1,20).sum(1)==18).all()
    for folder in HISTORY:
        with np.load(folder/'design.npz') as f:
            for name in f:
                if 'seed' in name.lower() and np.intersect1d(all_ids,f[name]).size:
                    raise ValueError('Historical ID',folder,name)
    return g


def checked():
    v=design()
    with np.load(ROOT/'design.npz') as f:
        assert set(f)==set(v)
        for key,x in v.items():
            np.testing.assert_array_equal(x,f[key])
    return v


def phases(t,law,u,v):
    if law not in LAWS:
        raise ValueError(law)
    if law[0]!='F':
        return initial(t,law[0],u,v)
    shared,split=initial(t,'E',u,v)
    x=np.clip((t+.20)/.16,0.,1.)
    # The continuous correction vanishes before the entry exposure begins.
    lag=u*(DELTA+.5*H)
    assert u+1.5*lag/.16<RATE and 6*lag/.16**2<RATE/H
    return shared-lag*(1-x*x*(3-2*x)),split


def bodies(t,law,parameters,rotation):
    r,phi,sgn,first,u,v,mx,my,dx,dy=parameters
    common,apart=phases(t,law,u,v)
    code=np.array([first,-first])[:,None,None]
    angle=phi+sgn*(common[None]+apart[None]*code)+rotation[:,:,None]
    step=r*unit(angle)
    center=np.array([mx,my])+t[...,None]*np.array([dx,dy])
    return center[None,:,:,None,:]+np.stack([step,-step],axis=-2),angle


def capture(seed,law,base,development=False):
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
    if development:
        if law not in ('E','D'):
            raise ValueError('Development uses only E and D')
        # No post-entry trajectory or image. Fill unused sensor API slots with t=0.
        pos=bodies(t[:5],law,parameters,np.zeros((2,5)))[0]
        visible=pos[:1]+jitter[None,:5,None,None]
        fake=visible[:,np.r_[0:5,4,4,4,4]]
        prefix=integrate(seed,hom,fake,polarity[:9],False)[1,0,:5]
        return dict(gray=prefix,hom=hom,width=width[:5],polarity=polarity[:5],
                    parameters=parameters,jitter=jitter[:5],seed=seed)
    rotation=np.zeros((2,len(ALL)))
    slot=5 if law[0] in 'EF' else 7
    offset=0. if law[0] in 'EF' else 1.
    peak=RATE*((.75 if law[0] in 'EF' else .25)-2*DELTA-H)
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
    exposures=integrate(seed,hom,sources,polarity[:9],law.endswith('T'))
    flat=exposures[0,0,4]
    np.testing.assert_array_equal(exposures[0,:,4],np.broadcast_to(flat,exposures[0,:,4].shape))
    frames=exposures[1].reshape(3,2,9,2,120,160)
    for j,slot_id in enumerate((6,9,10)):
        image=frames[j]
        if not j:
            images[:,:9]=image
        else:
            keep=np.arange(9)!=6
            np.testing.assert_array_equal(image[:,keep],images[:,:9][:,keep])
            images[:,slot_id]=image[:,6]
    np.testing.assert_array_equal(images[0,:5],images[1,:5])
    return dict(seed=seed,flat=flat,parameters=parameters,envelope=envelope,actual=actual[:,:,4],
                target=target,rotation=rotation,hom=hom,polarity=polarity,width=width,jitter=jitter,
                **pack(images))


def prefix(gray,meta):
    if set(meta)!={'hom','width','polarity'} or gray.shape[1:]!=(5,2,120,160):
        raise ValueError('Unexpected prefix')
    return dict(**pack(gray[:,None]),**meta)


def develop():
    if CAL.exists() or BOUND.exists():
        raise FileExistsError('Calibration already frozen')
    g=checked()
    meter=models()[0]['meter']
    (ROOT/'dev').mkdir(exist_ok=True)
    files=[ROOT/'design.npz']
    data=[]
    for j in range(DEV//SHARD):
        ids=g['development_seed'][SHARD*j:SHARD*(j+1)]
        path=ROOT/'dev'/f'prefix_{j:02d}.npz'
        if not path.exists():
            rows=[stack([capture(int(i),k,g['hom'],True) for i in ids]) for k in 'ED']
            for key,z in rows[0].items():
                if key!='gray':
                    np.testing.assert_array_equal(z,rows[1][key])
            npz(path,**{k:z for k,z in rows[0].items() if k!='gray'},
                gray=np.stack([r['gray'] for r in rows]))
            del rows
        with np.load(path) as f:
            np.testing.assert_array_equal(f['seed'],ids)
            meta={k:f[k] for k in ('hom','width','polarity')}
            samples=[observations(prefix(gray,meta),meter)[:,0] for gray in f['gray']]
            data.append(np.stack(samples))
        files.append(path)
    features=np.concatenate(data,axis=1)
    path=ROOT/'development.npz'
    npz(path,x=features)
    files.append(path)
    fit=calibrate(features)
    save(CAL,dict(model=fit,development='E,D',meter=FROZEN,
                  sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files}))
    print('Calibration',digest(CAL),fit['absbest'],fit['classic'],flush=True)


def validate(record):
    for name,want in record['sha256'].items():
        assert digest(ROOT/name)==want


def calibrated(locked):
    if digest(CAL)!=locked:
        raise ValueError('Unregistered calibration')
    record=load(CAL)
    assert record['meter']==FROZEN and len(record['sha256'])==DEV//SHARD+2
    validate(record)
    return record['model']


def extract(camera):
    """Read exactly the first five images of the first of two verified equal prefixes."""
    if set(camera)!=set(PIXELS):
        raise ValueError('Camera only')
    counts=camera['counts']
    n=len(counts)
    mask=np.zeros_like(counts,bool)
    mask[:,0,:5]=True
    take=np.repeat(mask.ravel(),counts.ravel())
    raw=np.zeros((n*10,19200),'u1')
    row=np.repeat(np.arange(n*10),counts[mask])
    raw[row,camera['index'][take]]=camera['pixels'][take]
    meta={k:camera[k][:,:5] for k in ('width','polarity')}
    meta['hom']=camera['hom']
    return raw.reshape(n,5,2,120,160),meta


def predict(camera,flat,weights,model):
    gray,meta=extract(camera)
    meter=weights[2][0]['meter']
    x=observations(prefix(gray,meta),meter)[:,0]
    gray[:,4]=flat
    alt=observations(prefix(gray,meta),meter)[:,0]
    decisions=diagnostics(x,alt,model)
    answers=previous(camera,weights)
    old=answers.pop('choices')
    np.testing.assert_array_equal(old[:,0],decisions['choices'][:,:14])
    np.testing.assert_array_equal(old[:,0],old[:,1])
    np.testing.assert_allclose(x[:,:11],answers['speeds'][:,0],atol=1.e-12,rtol=0)
    return dict(**answers,**decisions,features=x,flat_features=alt)


def freeze(locked):
    if BOUND.exists():
        raise FileExistsError('Evaluation already frozen')
    g=checked()
    model=calibrated(locked)
    weights=params()
    files=[ROOT/'design.npz',CAL]
    (ROOT/'bank').mkdir(exist_ok=True)
    for k in LAWS:
        result=ROOT/(k+'_potential.npz')
        arrays=[]
        for j in range(N//SHARD):
            p=bank(k,j)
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
                    arrays.append(predict({field:f[field] for field in PIXELS},f['flat'],weights,model))
            files.append(p)
        if arrays:
            npz(result,**{key:np.concatenate([p[key] for p in arrays]) for key in arrays[0]})
        with np.load(result) as f:
            assert f['policies'].shape==(N,3,2,len(METHODS),2)
            for key in ('choices','symmetric','inverted'):
                assert f[key].shape==(N,len(CONTROLLERS)-1)
        del arrays
        files.append(result)
        print(k,N,flush=True)
    save(BOUND,dict(meter=FROZEN,gate=ORIGINAL,pair=PAIR,methods=METHODS,clocks=CONTROLLERS,
                    sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files}))


def verify():
    info=load(BOUND)
    assert info['meter']==FROZEN and info['gate']==ORIGINAL and info['pair']==PAIR
    assert info['methods']==METHODS and info['clocks']==CONTROLLERS
    assert len(info['sha256'])==2+len(LAWS)*(N//SHARD+1)
    validate(info)
    calibrated(info['sha256'][CAL.name])
    return digest(BOUND)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if sys.argv[1:]==['design']:
        path=ROOT/'design.npz'
        if not path.exists():
            npz(path,**design())
        checked()
        print(digest(path))
    elif sys.argv[1:]==['develop']:
        develop()
    elif len(sys.argv)==3 and sys.argv[1]=='freeze':
        freeze(sys.argv[2])
        print(verify())
    else:
        raise SystemExit('Use design, develop or freeze CALIBRATION_SHA256')
