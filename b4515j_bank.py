"""B45.15j. Fit from archived development prefixes and render an unseen matched test."""
import sys
import numpy as np
from b4514_bank import integrate
from b4514_grid import TAPS
from b4515_grid import models, FROZEN, PREVIOUS, npz, save
from b4515e_fit import ORIGINAL
from b4515g_bank import PAIR
from b4515i_bank import (HISTORY as PRIOR, stack, params, predict as inherited, PIXELS, METHODS,
                         capture, calibrated as previous_fit, bodies, prefix, extract)
from b4515i_policy import observations
from b4515j_spec import (ROOT, DEVELOPMENT, CALIBRATION, DEV, LAWS, N, SHARD, ALL, SELECT,
                         CONTROLLERS, OLD, FLAT, bank, digest, load)
from b4515j_edge import measure
from b4515j_policy import fit, diagnostics

HISTORY=(*PRIOR,DEVELOPMENT)
CAL=ROOT/'calibration.json'
BOUND=ROOT/'bound.json'


def design():
    models()
    def perm(k,n):
        return np.stack([np.random.default_rng([451600,k,b]).permutation(20) for b in range(n//20)])
    with np.load(PREVIOUS/'design.npz') as f:
        g=dict(hom=f['hom'],stamps=ALL,select=SELECT,taps=TAPS)
    g['seed']=(1463300000+100*np.arange(N//20)[:,None]+perm(1,N)).ravel()
    g['keep']=perm(2,N).ravel()<18
    all_ids=g['seed']
    assert len(np.unique(all_ids))==N and (g['keep'].reshape(-1,20).sum(1)==18).all()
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


def legacy():
    return previous_fit(CALIBRATION)


def companion(record,i):
    """Only the entry exposure. No alternate or unobserved time is rendered."""
    times=record['width'][i,4]*TAPS[None]/8
    xy=[]
    for k in 'ED':
        p=bodies(times,k,record['parameters'][i],np.zeros((2,1)))[0]
        xy.append(p[0]+record['jitter'][i,4])
    # Third row is padding for the inherited general-purpose nine-time renderer.
    positions=np.stack([*xy,xy[0]]).repeat(9,axis=1)
    image=integrate(int(record['seed'][i]),record['hom'][i],positions,
                    np.full(9,record['polarity'][i,4]),False)
    np.testing.assert_array_equal(image[1,:2,4],record['gray'][:,i,4])
    return image[0,:2,4]


def training(raw,meter):
    meta={key:raw[key] for key in ('hom','width','polarity')}
    flat=np.stack([companion(raw,i) for i in range(len(raw['seed']))],axis=1)
    def recorded(frames):
        x=observations(prefix(frames,meta),meter)[:,0]
        rate,center=measure(frames,meta)
        return np.column_stack([x,rate]),center
    entry=[]
    for i in range(2):
        a=raw['gray'][i]
        b=a.copy()
        b[:,4]=flat[i]
        x,p=recorded(a)
        y,q=recorded(b)
        entry.append(dict(ramp=x,uniform=y,centers=p,flat_centers=q))
    return dict(flat=flat,**{k:np.stack([e[k] for e in entry]) for k in entry[0]})


def develop():
    if CAL.exists() or BOUND.exists():
        raise FileExistsError('Calibration already frozen')
    checked()
    old=legacy()
    meter=models()[0]['meter']
    with np.load(DEVELOPMENT/'development.npz') as values:
        expected=values['x']
    with np.load(DEVELOPMENT/'design.npz') as f:
        ids=f['development_seed']
    (ROOT/'dev').mkdir(exist_ok=True)
    files=[ROOT/'design.npz']
    data=[]
    for j in range(DEV//SHARD):
        path=ROOT/'dev'/f'edge_{j:02d}.npz'
        sl=slice(j*SHARD,(j+1)*SHARD)
        if not path.exists():
            with np.load(DEVELOPMENT/'dev'/f'prefix_{j:02d}.npz') as f:
                raw=dict(f)
            np.testing.assert_array_equal(raw['seed'],ids[sl])
            npz(path,seed=raw['seed'],**training(raw,meter))
        with np.load(path) as f:
            np.testing.assert_array_equal(f['seed'],ids[sl])
            np.testing.assert_allclose(f['ramp'][:,:,:13],expected[:,sl],atol=1.e-12,rtol=0)
            data.append([f['ramp'],f['uniform']])
        files.append(path)
    a,b=[np.concatenate(batch,axis=1) for batch in zip(*data)]
    new=fit(a,b,old)
    save(CAL,dict(model=new,meter=FROZEN,source=CALIBRATION,
                  sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files}))
    print('Calibration',digest(CAL),new['edge_best'],new['classic_best'],new['flat_best'],flush=True)


def validate(record):
    for name,want in record['sha256'].items():
        assert digest(ROOT/name)==want


def calibrated(locked):
    if digest(CAL)!=locked:
        raise ValueError('Unregistered calibration')
    record=load(CAL)
    assert record['meter']==FROZEN and len(record['sha256'])==DEV//SHARD+1
    assert record['source']==CALIBRATION
    validate(record)
    legacy()
    return record['model']


def predict(camera,flat,weights,old,model):
    # The new clock is computed exclusively from prefix-only measurements.
    gray,meta=extract(camera)
    meter=weights[2][0]['meter']
    def read(images):
        prefix_x=observations(prefix(images,meta),meter)[:,0]
        extra,position=measure(images,meta)
        return np.column_stack([prefix_x,extra]),position
    x,p=read(gray)
    gray[:,4]=flat
    y,q=read(gray)
    clocks=diagnostics(x,y,old,model)
    d=inherited(camera,flat,weights,old)
    for k in ('choices','symmetric'):
        np.testing.assert_array_equal(d[k],clocks[k][:,:len(OLD)])
    np.testing.assert_array_equal(d['features'],x[:,:13])
    np.testing.assert_array_equal(d['flat_features'],y[:,:13])
    d.update(clocks,extra=x[:,13:],flat_extra=y[:,13:],edge_centers=p,flat_centers=q)
    return d


def freeze(locked):
    if BOUND.exists():
        raise FileExistsError('Evaluation already frozen')
    g=checked()
    model=calibrated(locked)
    baseline=legacy()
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
                    arrays.append(predict({field:f[field] for field in PIXELS},f['flat'],weights,baseline,model))
            files.append(p)
        if arrays:
            npz(result,**{key:np.concatenate([p[key] for p in arrays]) for key in arrays[0]})
        with np.load(result) as f:
            assert f['policies'].shape==(N,3,2,len(METHODS),2)
            for key in ('choices','symmetric'):
                assert f[key].shape==(N,len(CONTROLLERS)-1)
            assert f['uniform'].shape==(N,len(FLAT))
        del arrays
        files.append(result)
        print(k,N,flush=True)
    save(BOUND,dict(meter=FROZEN,gate=ORIGINAL,pair=PAIR,methods=METHODS,clocks=CONTROLLERS,flat=FLAT,
                    sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files}))


def verify():
    info=load(BOUND)
    assert info['meter']==FROZEN and info['gate']==ORIGINAL and info['pair']==PAIR
    assert info['methods']==METHODS and info['clocks']==CONTROLLERS and info['flat']==FLAT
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
