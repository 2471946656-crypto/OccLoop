"""Physical camera generation and pre-score binding for OccLoop B45.15l."""
import sys
import numpy as np
from b4514_bank import integrate
from b4514_grid import pack,TAPS
from b4515_grid import models,FROZEN,PREVIOUS,npz,save
from b4515e_fit import ORIGINAL
from b4515g_bank import PAIR
from b4515h_bank import stack,params,PIXELS,METHODS,predict as decode
from b4515h_score import image_rows
from b4515i_bank import extract,bodies
import b4515k_bank as previous
from b4515l_develop import CAL,PILOT,DEVFILE,mosaic
from b4515l_edge import instrument
from b4515l_policy import apply,NAMES
from b4515l_spec import (ROOT,PRIOR,FIT,PREV,N,SHARD,STATES,LAWS,CONDITIONS,EXPOSURE,ACTIVE,
                         CHOICES,ALL,SELECT,bank,potential,digest,load)

HISTORY=(*previous.HISTORY,PRIOR)
BOUND=ROOT/'bound.json'
same=np.testing.assert_array_equal


def design():
    models()
    def perm(k):
        return np.stack([np.random.default_rng([451620,k,b]).permutation(20) for b in range(N//20)])
    with np.load(PREVIOUS/'design.npz') as f:
        g=dict(hom=f['hom'],stamps=ALL,select=SELECT,taps=TAPS)
    g['seed']=(1465500000+100*np.arange(N//20)[:,None]+perm(1)).ravel()
    g['keep']=perm(2).ravel()<18
    def offset(s):
        rng=np.random.default_rng([451621,int(s)])
        return rng.choice([-1.,1.])*rng.uniform(.004,.008)
    g['beta']=np.array([offset(s) for s in g['seed']])
    assert len(np.unique(g['seed']))==N and (g['keep'].reshape(-1,20).sum(1)==18).all()
    assert len(HISTORY)==22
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


def reverse(row,law):
    """Alternate per-pixel temporal weights, same sensor response, no extra observation."""
    t=row['width'][4]*TAPS[None]/8
    a=bodies(t,law,row['parameters'],np.zeros((2,1)))[0]
    same(a[0],a[1])
    pos=a[0,0]+row['jitter'][4]
    taps=np.broadcast_to(pos,(3,9,*pos.shape))
    cmd=np.full(9,-row['polarity'][4])
    result=integrate(int(row['seed']),row['hom'],taps,cmd,law.endswith('T'))
    same(result[0,0,4],row['flat'])
    return result[1,0,4]


def render(seeds,law,grid,offsets):
    pair=[previous.capture(int(s),law,grid,b) for s,b in zip(seeds,offsets,strict=True)]
    sensors=[]
    for records in zip(*pair):
        rig=stack(records)
        plus=image_rows(rig)[:,0,4].reshape(-1,2,120,160)
        minus=np.stack([reverse(row,law) for row in records])
        rig['mosaic']=mosaic(plus,minus)
        sensors.append(rig)
    first,second=sensors
    additions={'shift_'+k:second[k] for k in (*previous.SPARSE,'mosaic','flat')}
    return dict(**first,**additions,beta=offsets)


def camera(raw,state,arm):
    """Only two complete arms. U is a separate schedule-only control."""
    if arm not in EXPOSURE:
        raise ValueError('Unknown camera')
    x=previous.camera(raw,state)
    if arm=='M':
        key='shift_mosaic' if STATES[state][1] else 'mosaic'
        pixels=image_rows(x)
        pixels[:,:,4]=raw[key].reshape(len(pixels),1,2,-1)
        x.update(pack(pixels.reshape(*pixels.shape[:-1],120,160)))
    assert set(x)==set(PIXELS)
    return x


def calibrated():
    if digest(CAL)!=FIT:
        raise ValueError('Unexpected fit')
    values=load(CAL)
    assert values['advance'] and values['meter']==FROZEN and values['names']==NAMES
    for key,h in values['sha256'].items():
        assert digest(ROOT/key)==h
    return values['models'],previous.calibrated(PREV)


def tag(d,source):
    return {source+'_'+key:v for key,v in d.items()}


def predict(packet,arm,weights,locked):
    if set(packet)!=set(PIXELS):
        raise ValueError('No state or renderer metadata in the estimator')
    obs=instrument(*extract(packet),weights[2][0]['meter'])
    ans=apply(obs,locked[0][EXPOSURE[arm]])
    if arm=='W':
        baseline=previous.predict(packet,weights,locked[1])
        same(obs['b'],baseline['b'])
        choices=baseline.pop('choices')
    else:
        baseline=decode(packet,weights)
        old=baseline.pop('choices')
        same(old[:,0],old[:,1])
        baseline['original']=old
        choices=old[:,0,1:4]
    all_choices=np.column_stack([choices,ans['choices']])
    assert all_choices.shape==(len(obs['b']),len(ACTIVE[arm]))
    return dict(**baseline,**tag(obs,'local'),local_margins=ans['margins'],choices=all_choices)


def uniform(packet,uniform_entry,weights,model):
    """No identity decoding. The original entry is removed before measurement."""
    x,meta=extract(packet)
    x[:,4]=uniform_entry
    obs=instrument(x,meta,weights[2][0]['meter'])
    return tag(dict(**obs,**apply(obs,model)),'uniform')


def freeze():
    if BOUND.exists():
        raise FileExistsError('Bank is already frozen')
    g=checked()
    locked=calibrated()
    weights=params()
    files=[CAL,PILOT,DEVFILE,ROOT/'design.npz']
    (ROOT/'bank').mkdir(exist_ok=True)
    for law in LAWS:
        for j in range(N//SHARD):
            sl=slice(SHARD*j,SHARD*(j+1))
            path=bank(law,j)
            if not path.exists():
                raw=render(g['seed'][sl],law,g['hom'],g['beta'][sl])
                npz(path,keep=g['keep'][sl],**raw)
                del raw
            with np.load(path) as f:
                for key in ('keep','seed','beta'):
                    same(f[key],g[key][sl])
                for prefix in ('','shift_'):
                    assert f[prefix+'counts'].shape==(SHARD,2,11,2)
                    assert f[prefix+'counts'].sum()==len(f[prefix+'pixels'])==len(f[prefix+'index'])
                    for kind in ('mosaic','flat'):
                        assert f[prefix+kind].shape==(SHARD,2,120,160)
            files.append(path)
        print(law,'acquired',flush=True)
        for state in STATES:
            for arm in EXPOSURE:
                path=potential(law+state+arm)
                if not path.exists():
                    parts=[]
                    for j in range(N//SHARD):
                        with np.load(bank(law,j)) as f:
                            img=camera(f,state,arm)
                            prediction=predict(img,arm,weights,locked)
                            if arm=='M':
                                key='shift_flat' if STATES[state][1] else 'flat'
                                prediction.update(uniform(img,f[key],weights,locked[0]['flat']))
                        parts.append(prediction)
                        del img
                    npz(path,**previous.stack_data(parts))
                    del parts
                with np.load(path) as f:
                    assert f['policies'].shape==(N,3,2,len(METHODS),2)
                    assert f['choices'].shape==(N,len(ACTIVE[arm]))
                    assert f['local_margins'].shape==(N,len(NAMES))
                    if arm=='M':
                        assert f['uniform_choices'].shape==(N,len(NAMES))
                files.append(path)
                print(law+state+arm,'answers frozen',flush=True)
    save(BOUND,dict(meter=FROZEN,gate=ORIGINAL,pair=PAIR,legacy=PREV,clocks=CHOICES,
                    methods=METHODS,conditions=CONDITIONS,states=list(STATES),uniform=NAMES,
                    sha256={f.relative_to(ROOT).as_posix():digest(f) for f in files}))


def verify():
    v=load(BOUND)
    assert v['clocks']==CHOICES and v['methods']==METHODS and v['states']==list(STATES)
    assert v['meter']==FROZEN and v['gate']==ORIGINAL and v['pair']==PAIR and v['legacy']==PREV
    assert v['conditions']==CONDITIONS and v['uniform']==NAMES and len(v['sha256'])==124
    for k,h in v['sha256'].items():
        assert digest(ROOT/k)==h
    calibrated()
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
    elif sys.argv[1:]==['freeze']:
        freeze()
        print(verify())
    else:
        raise SystemExit('Specify design or freeze')
