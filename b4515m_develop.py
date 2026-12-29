"""B45.15m development phase. Same group folds, new illumination and nuisance variables."""
from pathlib import Path
import csv,io,json
import numpy as np
from b4515_grid import models,FROZEN,npz,save
from b4515j_spec import DEVELOPMENT,DEV,SHARD,digest
from b4515l_policy import NAMES,MAIN,fit,apply,INPUTS
from b4515l_edge import instrument as original
from b4515l_develop import DEVFILE as BENCH,CAL as PARENT
from b4515l_spec import FIT
from b4515m_camera import config,ideal,positions,expose
from b4515m_edge import instrument,correct

ROOT=Path(__file__).resolve().parent/'b45'/'spectrum'
MODES=['L','W','U','N']
PROC=['raw','balance','shared']
ARMS=[m+'_'+a for m in MODES for a in PROC]
DEVFILE=ROOT/'development.npz'
CAL=ROOT/'calibration.json'
PILOT=ROOT/'pilot.csv'


def draw(r,i,benchmark):
    xy=np.stack([positions(r,i,k) for k in ['F','D']])
    row=int(r['seed'][i])
    settings=config(row)
    def read(params):
        return expose(row,r['hom'][i],r['polarity'][i,4],xy,params)
    np.testing.assert_array_equal(read(ideal()),benchmark[[1,0,2]])
    out=read(settings)
    none=settings.copy()
    none[:,4:]=0.
    extra=read(none)
    return np.concatenate([out,extra[:1]]),settings


def measure():
    if digest(PARENT)!=FIT or digest(BENCH)!=json.loads(PARENT.read_bytes())['sha256'][BENCH.name]:
        raise ValueError('Missing frozen reference')
    meter=models()[0]['meter']
    with np.load(DEVELOPMENT/'design.npz') as f:
        seed=f['development_seed']
    with np.load(BENCH) as f:
        np.testing.assert_array_equal(f['seed'],seed)
        entry=f['entry']
    storage=[]
    for j in range(DEV//SHARD):
        with np.load(DEVELOPMENT/'dev'/f'prefix_{j:02d}.npz') as f:
            r=dict(f)
        sl=slice(j*SHARD,(j+1)*SHARD)
        np.testing.assert_array_equal(seed[sl],r['seed'])
        meta={k:r[k] for k in ['width','polarity','hom']}
        created=[draw(r,i,entry[:,:,j*SHARD+i]) for i in range(SHARD)]
        images=np.stack([x[0] for x in created],axis=2)
        readouts=[]
        levels=[]
        for pair in images:
            options=[[],[],[]]
            for frames in pair:
                x=r['gray'][1].copy()
                x[:,4]=frames
                a,gain=correct(x,meta)
                levels.append(gain)
                options[0].append(original(x,meta,meter))
                options[1].append(original(a,meta,meter))
                options[2].append(instrument(a,meta,meter))
            readouts.extend([a for sub in options for a in sub])
        row={name:np.stack([s[name] for s in readouts]).reshape(len(ARMS),2,SHARD,*readouts[0][name].shape[1:])
             for name in INPUTS}
        row['entry']=images
        row['gain']=np.stack(levels).reshape(len(MODES),2,SHARD,2,3)
        storage.append(row)
        print('Development block',j+1,flush=True)
    return dict(seed=seed,fold=np.arange(DEV)%5,params=np.stack([config(s) for s in seed]),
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
    passed=total['L_shared']<160 and total['U_shared']-total['L_shared']>=64
    csvfile=io.StringIO()
    writer=csv.writer(csvfile,lineterminator='\n')
    writer.writerow(['arm','rule','early_errors','late_errors','all_errors','both_wrong',
                     *[f'fold_{j}' for j in range(5)]])
    writer.writerows(rows)
    return out,dict(meter=FROZEN,parent=FIT,arms=ARMS,names=NAMES,models=models,oof_errors=total,advance=passed),csvfile.getvalue()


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
