"""Only archived development groups. No design IDs or outcomes from evaluations."""
from pathlib import Path
import csv
import io
import json
import numpy as np
from b4514_bank import integrate
from b4514_grid import TAPS
from b4515_grid import models,FROZEN,npz,save
from b4515i_bank import bodies
from b4515j_spec import DEVELOPMENT,DEV,SHARD,ALL,digest
from b4515l_edge import instrument,PARITY
from b4515l_policy import NAMES,MAIN,fit,apply,INPUTS

ROOT=Path(__file__).resolve().parent/'b45'/'mosaic'
ARMS=['whole','mosaic','flat']
DEVFILE=ROOT/'development.npz'
CAL=ROOT/'calibration.json'
PILOT=ROOT/'pilot.csv'


def mosaic(normal,reverse):
    if normal.dtype!=np.uint8 or normal.shape!=reverse.shape or reverse.dtype!=np.uint8:
        raise ValueError('Require registered 8-bit images')
    return np.where(PARITY==1,normal,reverse)


def companion(record,i):
    # This generator only knows about the first five pairs.
    w=record['width'][i]
    taps=ALL[:5,None]+w[:,None]*TAPS/8
    a=[bodies(taps,k,record['parameters'][i],np.zeros((2,5)))[0][0] for k in ('E','F','D')]
    np.testing.assert_array_equal(a[0][4],a[1][4])
    np.testing.assert_allclose(a[1][:4],a[2][:4],rtol=0,atol=2.e-15)
    np.testing.assert_array_equal(a[1][4,4],a[2][4,4])
    bodies_now=np.stack([v[4]+record['jitter'][i,4] for v in a])
    pos=bodies_now[:,None].repeat(9,axis=1)
    polarity=np.full(9,record['polarity'][i,4])
    def draw(p):
        return integrate(int(record['seed'][i]),record['hom'][i],pos,p,False)[:,1:,4]
    plus,minus=draw(polarity),draw(-polarity)
    np.testing.assert_array_equal(plus[1],record['gray'][:,i,4])
    np.testing.assert_array_equal(plus[0],minus[0])
    return np.stack([plus[1],mosaic(plus[1],minus[1]),plus[0]])


def measure():
    meter=models()[0]['meter']
    with np.load(DEVELOPMENT/'design.npz') as f:
        seed=f['development_seed']
    storage=[]
    for j in range(DEV//SHARD):
        with np.load(DEVELOPMENT/'dev'/f'prefix_{j:02d}.npz') as f:
            r=dict(f)
        np.testing.assert_array_equal(r['seed'],seed[j*SHARD:(j+1)*SHARD])
        meta={k:r[k] for k in ['width','polarity','hom']}
        entry=np.stack([companion(r,i) for i in range(SHARD)],axis=2)
        sets=[]
        for arm in entry:
            for frames in arm:
                x=r['gray'][1].copy()
                x[:,4]=frames
                sets.append(instrument(x,meta,meter))
        record={k:np.stack([s[k] for s in sets]).reshape(3,2,SHARD,*sets[0][k].shape[1:])
                for k in INPUTS}
        record['entry']=entry
        storage.append(record)
    return dict(seed=seed,fold=np.arange(DEV)%5,
                **{k:np.concatenate([x[k] for x in storage],axis=2) for k in storage[0]})


def subset(d,arm,ix):
    return {k:d[k][arm][:,ix].reshape(-1,*d[k].shape[3:]) for k in INPUTS}


def cross_validate(d):
    """Recalculate OOF choices and then a 320-group model for each arm."""
    out=np.zeros((len(ARMS),2,DEV,len(NAMES)),'i1')
    models={}
    rows=[]
    for i,arm in enumerate(ARMS):
        for j in range(5):
            test=np.flatnonzero(d['fold']==j)
            train=np.flatnonzero(d['fold']!=j)
            assert len(train)==256 and len(test)==64 and not np.intersect1d(test,train).size
            a=fit(subset(d,i,train))
            pred=apply(subset(d,i,test),a)
            out[i][:,test]=pred['choices'].reshape(2,len(test),-1)
        models[arm]=fit(subset(d,i,np.arange(DEV)))
        for h,k in enumerate(NAMES):
            miss=out[i,:,:,h]!=np.array([1,2])[:,None]
            rows.append([arm,k,*miss.sum(axis=1),miss.sum(),np.all(miss,axis=0).sum(),
                         *(miss[:,d['fold']==j].sum() for j in range(5))])
    assert np.isin(out,[1,2]).all()
    total={k:int(n) for k,name,_,_,n,*_ in rows if name==MAIN}
    passed=total['mosaic']<160 and total['flat']-total['mosaic']>=64
    csvfile=io.StringIO()
    writer=csv.writer(csvfile,lineterminator='\n')
    writer.writerow(['arm','rule','early_errors','late_errors','all_errors','both_wrong',
                     *[f'fold_{j}' for j in range(5)]])
    writer.writerows(rows)
    return out,dict(meter=FROZEN,arms=ARMS,names=NAMES,models=models,oof_errors=total,advance=passed),csvfile.getvalue()


def check():
    with np.load(DEVFILE) as f:
        info=dict(f)
    pred,values,lines=cross_validate(info)
    np.testing.assert_array_equal(pred,info['choices'])
    assert PILOT.read_text('utf-8')==lines
    saved=json.loads(CAL.read_bytes())
    assert saved['sha256']=={p.name:digest(p) for p in (DEVFILE,PILOT)}
    for k,v in values.items():
        if k!='models':
            assert saved[k]==v
    for i,arm in enumerate(ARMS):
        x=subset(info,i,np.arange(DEV))
        model=saved['models'][arm]
        ref=values['models'][arm]
        np.testing.assert_array_equal(apply(x,model)['choices'],apply(x,ref)['choices'])
        for k in model:
            np.testing.assert_allclose(model[k]['weights'],ref[k]['weights'],rtol=1.e-7,atol=1.e-8)
    print(digest(CAL),values['oof_errors'],values['advance'],flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    if not any(p.exists() for p in [DEVFILE,CAL,PILOT]):
        data=measure()
        results,doc,table=cross_validate(data)
        npz(DEVFILE,choices=results,**dict(sorted(data.items())))
        PILOT.write_bytes(table.encode())
        save(CAL,dict(**doc,sha256={p.name:digest(p) for p in [DEVFILE,PILOT]}))
    check()
