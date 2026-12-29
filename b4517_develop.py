"""Five-fold development of a causal reference memory. Never load an evaluation label."""
from pathlib import Path
import csv,io,sys
import numpy as np
from b4515_grid import FROZEN,models,npz,save
from b4515j_spec import DEVELOPMENT,DEV,SHARD,digest,load
from b4515l_policy import NAMES,MAIN,fit,apply,INPUTS
from b4515m_develop import CAL as PRECAL,DEVFILE as BENCH
from b4515m_spec import FIT
from b4515m_edge import instrument as original,correct
from b4517_memory import OPTIONS,balance,enrollment,decision
from b4517_sensor import pilot

ROOT=Path(__file__).resolve().parent/'b45'/'reference'
ARMS=[*OPTIONS,'W','U']
FIELDS=['G','T','X']
ARCHIVE=ROOT/'pilot.npz'
CAL=ROOT/'calibration.json'
TRIALS=ROOT/'pilot.csv'
same=np.testing.assert_array_equal
assert DEV==320 and SHARD==40 and len(ARMS)==11


def shard(j):
    return ROOT/'development'/f'history_{j:02d}.npz'


def raw_block(j):
    with np.load(DEVELOPMENT/'dev'/f'prefix_{j:02d}.npz') as f:
        return dict(f)


def observe(raw,x,entry,meter):
    meta={k:raw[k] for k in ['width','polarity','hom']}
    old={k:v if k=='hom' else v[:,:4] for k,v in meta.items()}
    states=[]
    for field in range(3):
        past=x[field]
        rows=[]
        gains=[]
        prepared=None
        steady=None
        for u in range(2):
            reports=[]
            for a in range(3):
                current=entry[int(field>0),a,u]
                prefix=np.concatenate([past,current[:,None]],axis=1)
                z,gain=balance(prefix,meta)
                if prepared is None:
                    steady=z[:,:4].copy()
                    prepared=enrollment(steady,old)
                same(z[:,:4],steady)
                features=decision(z,meta,meter,prepared)
                if a==0:
                    reports.extend(features.values())
                elif a==1:
                    reports.append(features['current'])
                else:
                    reports.append(features['paired'])
                if field==0 and a==0:
                    # Same unaugmented objective as B45.15m evaluated on this new history.
                    y,level=correct(prefix,meta)
                    same(y[:,4],z[:,4])
                    same(level,gain[:,4])
                    ref=original(z,meta,meter)
                    for k,v in features['current'].items():
                        np.testing.assert_allclose(v,ref[k],rtol=1.e-8,atol=1.e-9)
                gains.append(gain)
            assert len(reports)==len(ARMS)
            rows.append(reports)
        obs={k:np.stack([np.stack([t[k] for t in r]) for r in rows],axis=1)
             for k in sorted(INPUTS)}
        states.append(dict(**obs,memory_state=prepared['history'],
                           gain=np.stack(gains).reshape(2,3,SHARD,5,2,3)))
    return {k:np.stack([s[k] for s in states]) for k in states[0]}


def collect():
    if digest(PRECAL)!=FIT or digest(BENCH)!=load(PRECAL)['sha256'][BENCH.name]:
        raise ValueError('Parent calibration has changed')
    with np.load(BENCH) as f:
        seeds=f['seed']
        ref=f['entry'][0]
    meter=models()[0]['meter']
    archive=[]
    for j in range(DEV//SHARD):
        raw=raw_block(j)
        sl=slice(j*SHARD,(j+1)*SHARD)
        same(raw['seed'],seeds[sl])
        if shard(j).exists():
            with np.load(shard(j)) as f:
                same(f['seed'],raw['seed'])
                hist=f['white']
                lights=f['entry']
        else:
            reps=[pilot(raw,i) for i in range(SHARD)]
            hist=np.stack([a for a,_ in reps],axis=1)
            lights=np.stack([a for _,a in reps],axis=3)
            del reps
            npz(shard(j),seed=raw['seed'],white=hist,entry=lights)
        assert hist.shape==(3,SHARD,4,2,120,160)
        assert lights.shape==(2,3,2,SHARD,2,120,160)
        same(lights[0,0],ref[:,sl])
        archive.append(observe(raw,hist,lights,meter))
        del hist,lights
        print('Past and entry pairs',j+1,flush=True)
    def dim(k):
        return {'memory_state':1}.get(k,3)
    return dict(seed=seeds,fold=np.arange(DEV)%5,
                **{k:np.concatenate([s[k] for s in archive],axis=dim(k)) for k in archive[0]})


def subset(d,arm,ix):
    # Group the early appearances, then the late ones. Every condition stays with its group.
    frame={}
    for key in sorted(INPUTS):
        value=d[key][:,arm]
        data=value[:,:,ix].swapaxes(0,1)
        frame[key]=data.reshape(-1,*value.shape[3:])
    return frame


def recommended(out):
    hit={}
    for j,name in enumerate(ARMS):
        k=NAMES.index('between16' if name=='W' else MAIN)
        wrong=out[:,j,:,:,k]!=np.array([1,2])[None,:,None]
        hit[name]=dict(zip(FIELDS,map(int,wrong.sum((1,2)))))
    a,b,c,flat=(hit[k] for k in ('paired','memory','current','U'))
    joint=(all(a[k]<=c[k]-32 and a[k]<180 and a[k]<=flat[k]-64 for k in ('T','X'))
           and a['G']<=c['G']+24 and a['X']<=b['X']-32)
    stable=(b['T']<=c['T']-48 and b['T']<160 and b['G']<=c['G']+24
            and b['T']<=flat['T']-64)
    return dict(errors=hit,paired=joint,stable=stable,
                advance='paired' if joint else 'memory' if stable else None)


def validation(d):
    scores=np.zeros((3,len(ARMS),2,DEV,len(NAMES)),dtype='i1')
    parameters={}
    rows=[]
    for k,name in enumerate(ARMS):
        for j in range(5):
            train=np.flatnonzero(d['fold']!=j)
            test=np.flatnonzero(d['fold']==j)
            assert len(train)==256 and len(test)==64 and not np.intersect1d(train,test).size
            model=fit(subset(d,k,train))
            pred=apply(subset(d,k,test),model)['choices'].reshape(2,3,64,-1).swapaxes(0,1)
            scores[:,k][:,:,test,:]=pred
        parameters[name]=fit(subset(d,k,np.arange(DEV)))
        for x,field in enumerate(FIELDS):
            for h,rule in enumerate(NAMES):
                wrong=scores[x,k,:,:,h]!=np.array([1,2])[:,None]
                rows.append([name,field,rule,*wrong.sum(axis=1),wrong.sum(),wrong.all(0).sum(),
                             *(wrong[:,d['fold']==j].sum() for j in range(5))])
    assert np.isin(scores,[1,2]).all()
    doc=io.StringIO(newline='')
    writer=csv.writer(doc,lineterminator='\n')
    writer.writerow(['arm','field','rule','early_errors','late_errors','wrong','both_wrong',
                     *[f'fold_{j}' for j in range(5)]])
    writer.writerows(rows)
    record=dict(meter=FROZEN,parent=FIT,arms=ARMS,fields=FIELDS,rules=NAMES,
                fitted=parameters,gate=recommended(scores))
    return scores,record,doc.getvalue().encode()


def evidence():
    return [ARCHIVE,TRIALS,*[shard(j) for j in range(DEV//SHARD)]]


def check():
    info=load(CAL)
    assert info['sha256']=={p.relative_to(ROOT).as_posix():digest(p) for p in evidence()}
    with np.load(ARCHIVE) as f:
        d=dict(f)
    score,model,payload=validation(d)
    same(score,d['choices'])
    assert payload==TRIALS.read_bytes()
    for k,v in model.items():
        if k!='fitted':
            assert info[k]==v
    for k,name in enumerate(ARMS):
        full=subset(d,k,np.arange(DEV))
        same(apply(full,model['fitted'][name])['choices'],apply(full,info['fitted'][name])['choices'])
    print(digest(CAL),model['gate'],flush=True)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise ValueError('Run without flags to verify. --write is for initial development.')
    if sys.argv[1:]:
        if any(p.exists() for p in (ARCHIVE,CAL,TRIALS)):
            raise FileExistsError('Existing decision record')
        (ROOT/'development').mkdir(exist_ok=True)
        d=collect()
        pred,doc,rows=validation(d)
        npz(ARCHIVE,choices=pred,**dict(sorted(d.items())))
        TRIALS.write_bytes(rows)
        save(CAL,dict(**doc,sha256={p.relative_to(ROOT).as_posix():digest(p) for p in evidence()}))
    check()
