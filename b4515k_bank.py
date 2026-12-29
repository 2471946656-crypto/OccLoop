"""B45.15k matched images with an unannounced change of physical camera orientation."""
import sys
from unittest.mock import patch
import numpy as np
import b4515i_bank as simulator
from b4514_grid import pack,TAPS
from b4515_grid import models, FROZEN, PREVIOUS, npz, save
from b4515e_fit import ORIGINAL
from b4515g_bank import PAIR
from b4515h_bank import stack,params,PIXELS,METHODS,predict as previous
from b4515h_score import image_rows
from b4515j_bank import HISTORY as EARLIER,calibrated as old_fit,legacy
from b4515k_policy import instrument,fit,schedule
from b4515k_spec import (ROOT,DEVELOPMENT,PRIOR,KNOWN,OLDER,DEV,N,SHARD,STATES,CONDITIONS,
                         LAWS,ALL,SELECT,CHOICES,bank,potential,digest,load)

HISTORY=(*EARLIER,PRIOR)
CAL=ROOT/'calibration.json'
BOUND=ROOT/'bound.json'
SPARSE=('counts','index','pixels')


def design():
    models()
    def perm(k):
        return np.stack([np.random.default_rng([451610,k,b]).permutation(20) for b in range(N//20)])
    with np.load(PREVIOUS/'design.npz') as f:
        g=dict(hom=f['hom'],stamps=ALL,select=SELECT,taps=TAPS)
    g['seed']=(1464400000+100*np.arange(N//20)[:,None]+perm(1)).ravel()
    g['keep']=perm(2).ravel()<18
    def offset(s):
        rng=np.random.default_rng([451611,int(s)])
        return rng.choice([-1.,1.])*rng.uniform(.004,.008)
    g['beta']=np.array([offset(s) for s in g['seed']])
    assert len(np.unique(g['seed']))==N and (g['keep'].reshape(-1,20).sum(1)==18).all()
    assert len(HISTORY)==21
    for folder in HISTORY:
        with np.load(folder/'design.npz') as f:
            for name in f:
                if 'seed' in name.lower() and np.intersect1d(g['seed'],f[name]).size:
                    raise ValueError('Historical ID',folder,name)
    return g


def checked():
    g=design()
    with np.load(ROOT/'design.npz') as f:
        assert set(f)==set(g)
        for key,v in g.items():
            np.testing.assert_array_equal(v,f[key])
    return g


def rotate(h,beta):
    angles=np.array([beta,-beta])/2
    c,s=np.cos(angles),np.sin(angles)
    z=np.tile(np.eye(3),(2,1,1))
    z[:,0,0]=c
    z[:,1,1]=c
    z[:,1,0]=s
    z[:,0,1]=-s
    return h@z


def capture(seed,law,base,beta):
    # The original single-rig function always renders all shutter taps. Apply a
    # rotation to the second rig before projection, preserving the same noise fields.
    clean=simulator.capture(seed,law,base)
    moved=rotate(clean['hom'],beta)
    with patch.object(simulator,'setup',return_value=(moved,None)):
        shifted=simulator.capture(seed,law,base)
    for k in clean:
        if k not in (*SPARSE,'flat','hom'):
            np.testing.assert_array_equal(clean[k],shifted[k])
    return clean,shifted


def render(seeds,law,grid,offsets):
    batch=[capture(int(s),law,grid,b) for s,b in zip(seeds,offsets,strict=True)]
    clean,shift=[stack(v) for v in zip(*batch)]
    # Uniform entry companions of the inherited generator are not an input to this study.
    clean.pop('flat')
    return dict(**clean,**{'shift_'+k:shift[k] for k in SPARSE},beta=offsets)


def camera(raw,state):
    before,after=STATES[state]
    def observations(index):
        return {key:raw[('shift_' if index else '')+key] for key in SPARSE}
    data=observations(after)
    if before!=after:
        images=image_rows(data)
        images[:,:,:4]=image_rows(observations(before))[:,:,:4]
        data=pack(images.reshape(*images.shape[:-1],120,160))
    return dict(**data,**{k:raw[k] for k in ('hom','polarity','width')})


def develop():
    if CAL.exists() or BOUND.exists():
        raise FileExistsError('Already fitted')
    checked()
    old_fit(KNOWN)
    meter=models()[0]['meter']
    rows=[[],[]]
    with np.load(DEVELOPMENT/'design.npz') as f:
        ids=f['development_seed']
    for j in range(DEV//SHARD):
        with np.load(DEVELOPMENT/'dev'/f'prefix_{j:02d}.npz') as f:
            np.testing.assert_array_equal(f['seed'],ids[j*SHARD:(j+1)*SHARD])
            meta={k:f[k] for k in ['width','polarity','hom']}
            for i,image in enumerate(f['gray']):
                rows[i].append(instrument(image,meta,meter))
    obs=stack_data(rows[0]+rows[1])
    model=fit(obs)
    file=ROOT/'development.npz'
    npz(file,seed=ids,**obs)
    save(CAL,dict(model=model,legacy=KNOWN,aligned=OLDER,meter=FROZEN,
                  sha256={f.name:digest(f) for f in (file,ROOT/'design.npz')}))
    print('Calibration',digest(CAL),flush=True)


def stack_data(rows):
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def calibrated(h):
    if digest(CAL)!=h:
        raise ValueError('Unexpected calibration')
    v=load(CAL)
    assert v['legacy']==KNOWN and v['aligned']==OLDER and v['meter']==FROZEN
    for k,a in v['sha256'].items():
        assert digest(ROOT/k)==a
    return v['model'],old_fit(KNOWN),legacy()['thresholds']['aligned_fit']['cut']


def predict(packet,weights,locked):
    if set(packet)!=set(PIXELS):
        raise ValueError('No parameters or state in scheduling interface')
    obs=instrument(*simulator.extract(packet),weights[2][0]['meter'])
    controller=schedule(obs,*locked)
    ans=previous(packet,weights)
    old=ans.pop('choices')
    np.testing.assert_array_equal(old[:,0],old[:,1])
    np.testing.assert_array_equal(ans['speeds'][:,0,0],obs['meter'])
    np.testing.assert_array_equal(old[:,0,0],controller['choices'][:,7])
    return dict(**ans,**obs,**controller,original=old)


def freeze(h):
    """Resume only complete shards. If a file exists it is read, never overwritten."""
    if BOUND.exists():
        raise FileExistsError('Bank locked')
    g=checked()
    locked=calibrated(h)
    weights=params()
    files=[CAL,ROOT/'design.npz']
    (ROOT/'bank').mkdir(exist_ok=True)
    for law in LAWS:
        for j in range(N//SHARD):
            sl=slice(j*SHARD,(j+1)*SHARD)
            path=bank(law,j)
            if not path.exists():
                d=render(g['seed'][sl],law,g['hom'],g['beta'][sl])
                npz(path,keep=g['keep'][sl],**d)
                del d
            with np.load(path) as f:
                for key in ('keep','seed','beta'):
                    np.testing.assert_array_equal(f[key],g[key][sl])
                for key in ('','shift_'):
                    assert f[key+'counts'].shape==(SHARD,2,11,2)
                    assert f[key+'counts'].sum()==len(f[key+'pixels'])==len(f[key+'index'])
            files.append(path)
        print(law,'captured',flush=True)
        for state in STATES:
            path=potential(law+state)
            if not path.exists():
                pending=[]
                for j in range(N//SHARD):
                    with np.load(bank(law,j)) as f:
                        images=camera(f,state)
                    pending.append(predict(images,weights,locked))
                    del images
                npz(path,**stack_data(pending))
                del pending
            with np.load(path) as f:
                assert f['policies'].shape==(N,3,2,len(METHODS),2)
                assert f['choices'].shape==(N,len(CHOICES)-3)
                assert f['diff'].shape==(N,5,16)
            files.append(path)
            print(law+state,'predictions checked',flush=True)
    save(BOUND,dict(meter=FROZEN,gate=ORIGINAL,pair=PAIR,clocks=CHOICES,
                    methods=METHODS,conditions=CONDITIONS,states=list(STATES),
                    sha256={f.relative_to(ROOT).as_posix():digest(f) for f in files}))


def verify():
    v=load(BOUND)
    assert v['clocks']==CHOICES and v['methods']==METHODS and v['states']==list(STATES)
    assert v['meter']==FROZEN and v['gate']==ORIGINAL and v['pair']==PAIR
    assert v['conditions']==CONDITIONS and len(v['sha256'])==98
    for k,h in v['sha256'].items():
        assert digest(ROOT/k)==h
    calibrated(v['sha256'][CAL.name])
    return digest(BOUND)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if sys.argv[1:]==['design']:
        path=ROOT/'design.npz'
        if not path.exists():
            npz(path,**design())
        g=checked()
        print(digest(path),len(g['seed']),g['keep'].sum(),len(HISTORY))
    elif sys.argv[1:]==['develop']:
        develop()
    elif len(sys.argv)==3 and sys.argv[1]=='freeze':
        freeze(sys.argv[2])
        print(verify())
    else:
        raise SystemExit('Specify design, develop or freeze CALIBRATION_SHA256')
