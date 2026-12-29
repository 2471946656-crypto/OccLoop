"""One raw observation archive. Freeze all camera-only answers before evaluating labels."""
import sys
from itertools import product
import numpy as np
from b4513_grid import npz,save
from b4514_evidence import measure,readings
from b4516_camera import capture,HALF
from b4516_dp import decode
from b4516_spec import (ROOT,DATA,TIME,OMEGA,ALPHA,D,N,STEP,PLANS,GRID,IDS,LAWS,SENSORS,
                        OPTICS,COST,METER,LOCK,RESULTS,shard,frozen,meter,digest,load)

HISTORY=('.',*'arrow centering certainty clock gain horizon lenses local mosaic onset polarity readback '
          'registration rotor sampling spectrum speed translation trios turncount turns turns/guard value'.split())
DESIGN=DATA/'design.npz'
same=np.testing.assert_array_equal


def design():
    meter()
    def perm(k):
        return np.stack([np.random.default_rng([4516100,k,b]).permutation(20) for b in range(N//20)])
    seed=(1467700000+100*np.arange(N//20)[:,None]+perm(1)).ravel()
    keep=perm(2).ravel()<18
    assert len(np.unique(seed))==N and (keep.reshape(-1,20).sum(1)==18).all()
    old=[]
    for prefix in HISTORY:
        with np.load(ROOT.parent/prefix/'design.npz') as f:
            old.extend([f[name].ravel() for name in f.files if 'seed' in name.lower()])
    ids=np.concatenate(old)
    assert (len(HISTORY),len(old),len(ids),len(np.unique(ids)))==(24,115,58580,56820)
    assert not np.intersect1d(ids,seed).size
    with np.load(ROOT.parent/'arrow'/'design.npz') as f:
        hom=f['hom']
    return dict(seed=seed,keep=keep,grid=GRID,ids=IDS,hom=hom,limits=np.array([TIME,OMEGA,ALPHA,D]))


def checked():
    doc=design()
    with np.load(DESIGN) as f:
        assert set(f)==set(doc)
        for k,v in doc.items():
            same(v,f[k])
    return doc


def capture_many(law,seeds,base):
    rows=[capture(law,int(s),base) for s in seeds]
    return {k:np.stack([z[k] for z in rows]) for k in rows[0]}


def selected(data,optic,sensor,plan):
    """Return one nine-time observation stream for each world. Hidden parameters excluded."""
    ii=IDS[plan]
    value=data['values']
    gray=value[:,:,optic,0][:,:,ii].copy()
    if sensor==1:
        gray+=value[:,:,optic,1][:,:,ii]
    n=len(value)
    table=gray.reshape(n*2*9*2,(2*HALF)**2)
    r,p=np.nonzero(table)
    o=data['origin'][r//36,r%2]
    x=o[:,0]+p%(2*HALF)
    y=o[:,1]+p//(2*HALF)
    assert x.min()>=0 and x.max()<160 and y.min()>=0 and y.max()<120
    return dict(counts=np.bincount(r,minlength=len(table)).reshape(n*2,9,2),
                index=(x+160*y).astype('u2'),pixels=table[r,p],
                hom=data['hom'].repeat(2,0),width=data['width'][:,ii].repeat(2,0),
                polarity=data['polarity'][:,ii].repeat(2,0))


def apply(packet,plan,lit,model):
    if set(packet)!={'counts','index','pixels','hom','width','polarity'}:
        raise ValueError('Only nine observed image pairs and metadata')
    obs=measure(**{k:packet[k] for k in ('counts','index','pixels','hom')})
    speed=readings(dict(obs,width=packet['width'],polarity=packet['polarity']),model)
    y=decode(obs['center'],speed,plan,lit)
    return dict(center=obs['center'],rate=speed,**y)


def predictions(data,model):
    pred=[]
    for j,a,k in product(range(len(OPTICS)),range(len(SENSORS)),range(len(PLANS))):
        obs=selected(data,j,a,k)
        pred.append(apply(obs,list(PLANS)[k],bool(a),model))
    n=len(data['values'])
    y={}
    for key in pred[0]:
        shape=(len(OPTICS),len(SENSORS),len(PLANS),n,2,*pred[0][key].shape[1:])
        y[key]=np.moveaxis(np.stack([z[key] for z in pred]).reshape(shape),3,0)
    assert y['answer'].shape==(n,2,2,5,2,len(COST),2)
    return y


def freeze():
    if not __debug__ or LOCK.exists() or RESULTS.exists():
        raise RuntimeError('Protected first run')
    g=checked()
    (DATA/'bank').mkdir(exist_ok=True)
    model=meter()
    files=[DESIGN]
    for law in LAWS:
        parts=[]
        for j in range(N//STEP):
            name=shard(law,j)
            sl=slice(j*STEP,j*STEP+STEP)
            if not name.exists():
                raw=capture_many(law,g['seed'][sl],g['hom'])
                npz(name,keep=g['keep'][sl],**raw)
                del raw
            with np.load(name) as f:
                raw=dict(f)
            for k in ('seed','keep'):
                same(g[k][sl],raw[k])
            assert raw['values'].shape==(STEP,2,2,2,len(GRID),2,2*HALF,2*HALF)
            files.append(name)
            if not frozen(law).exists():
                parts.append(predictions(raw,model))
            del raw
            if (j+1)%4==0:
                print(law,j+1,'shards',flush=True)
        if parts:
            npz(frozen(law),**{k:np.concatenate([a[k] for a in parts]) for k in parts[0]})
        del parts
        with np.load(frozen(law)) as f:
            assert f['answer'].shape==(N,2,2,5,2,len(COST),2)
        files.append(frozen(law))
        print(law,'ready',flush=True)
    save(LOCK,dict(meter=METER,laws=LAWS,plans=PLANS,exposure=SENSORS,conditions=OPTICS,policies=COST,
                   sha256={p.relative_to(DATA).as_posix():digest(p) for p in files}))


def verify():
    lock=load(LOCK)
    assert lock['meter']==METER and lock['laws']==LAWS and lock['plans']==PLANS
    assert lock['exposure']==SENSORS and lock['conditions']==OPTICS and lock['policies']==COST
    assert len(lock['sha256'])==126
    for key,x in lock['sha256'].items():
        assert digest(DATA/key)==x
    return digest(LOCK)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    if sys.argv[1:]==['design']:
        DATA.mkdir(exist_ok=True)
        if not DESIGN.exists():
            npz(DESIGN,**design())
        x=checked()
        print(digest(DESIGN),len(x['seed']),x['keep'].sum(),x['grid'])
    elif sys.argv[1:]==['freeze']:
        freeze()
        print(verify())
    else:
        raise ValueError('Expected design or freeze')
