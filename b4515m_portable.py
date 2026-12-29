"""Verify the portable demo on every frozen L trajectory under its own chosen clock."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import importlib.util
from time import perf_counter_ns
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'spectrum'
BOUND='b67e5accba01a35ff0d1284bd0497093b0669ccfce09de1b6d58abb4b0e51e6a'
same=np.testing.assert_array_equal
spec=importlib.util.spec_from_file_location('recover',ROOT/'recover.py')
api=importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


def unpack(raw,rig):
    counts=raw[rig+'counts']
    out=np.zeros((counts.size,19200),'u1')
    slot=np.repeat(np.arange(len(out)),counts.ravel())
    out[slot,raw[rig+'index']]=raw[rig+'pixels']
    return out.reshape(40,2,11,2,120,160)


def verify(bank,meta,index,table,rig,controls,head,stats):
    before,after={'C':(0,0),'J':(0,1)}[rig]
    full=bank[after].copy()
    if before!=after:
        full[:,:,:4]=bank[before][:,:,:4]
    same(full[:,0,:5],full[:,1,:5])
    groups=np.arange(index,index+40)
    first=full[:,0,:5]
    hom=meta['hom']
    width=meta['width']
    cmd=meta['polarity']
    key=controls.index('shared_logit48')
    choices=table['choices'][groups,key]
    for i in range(0,40,8):
        a=slice(i,i+8)
        k,margin=api._plan(first[a],hom[a],width[a,:5],cmd[a,:5],'logit48')
        same(k,choices[a])
        np.testing.assert_allclose(margin,table['margins'][groups[a],key-3],atol=1.e-9,rtol=0)
    stats['prefixes']+=len(choices)
    for clock in (1,2):
        take=np.flatnonzero(choices==clock)
        ix=api.NEXT[clock]
        for j in range(0,len(take),8):
            local=take[j:j+8]
            ids=groups[local]
            obs=full[local][:,:,ix].reshape(-1,9,2,120,160)
            h=np.repeat(hom[local],2,0)
            w=np.repeat(width[local][:,ix],2,0)
            p=np.repeat(cmd[local][:,ix],2,0)
            address,mask,figures,paths=api._decode(obs,h,w,p,api.AXIS[ix])
            same(address.reshape(-1,2),table['address'][ids,clock])
            same(mask.reshape(-1,2),table['mask'][ids,clock])
            same(paths.reshape(-1,2,24),table['cuts'][ids,clock]&3==0)
            same(figures.reshape(-1,2,2),table['policies'][ids,clock,:,head,:])
            stats['packets']+=len(figures)
            stats['replies']+=figures.size
    if index==0:
        for policy in ('logit48','fisher48','fisher16','weighted'):
            c=controls.index('shared_'+policy)
            for group in [0,1,17]:
                j=groups[group]
                t=table['choices'][j,c]
                ix=api.NEXT[t]
                data=(full[group,group%2][:,:],hom[group],width[group],cmd[group],api.AXIS)
                x=[a if i==1 else a[ix] for i,a in enumerate(data)]
                req=api.query(*x,policy=policy)
                assert req.index==int(table['address'][j,t,group%2])+5
                assert req.seconds==api.AXIS[ix[req.index]]
                for value in (0,1):
                    result=req.resolve(value)
                    assert result['forced_exit']==table['policies'][j,t,group%2,head,value]
                stats['single_calls']+=1


def rate():
    with np.load(ROOT/'example.npz') as f:
        d=dict(f)
    start={k:v if k=='hom' else v[:5] for k,v in d.items()}
    data=[]
    for _ in range(125):
        t=perf_counter_ns()
        api.schedule(**start)
        v=perf_counter_ns()
        api.query(**d).resolve(0)
        u=perf_counter_ns()
        data.append([(v-t)/1.e6,(u-v)/1.e6])
    return dict(warmup=5,repeats=120,units='ms',columns=['schedule','query_including_recomputed_schedule'],
                median=np.median(data[5:],axis=0).tolist(),p95=np.percentile(data[5:],95,axis=0).tolist())


def check():
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    source=(ROOT/'bound.json').read_bytes()
    assert sha256(source).hexdigest()==BOUND
    ledger=json.loads(source)
    path=ROOT/'portable.json'
    stats=dict(prefixes=0,packets=0,replies=0,single_calls=0)
    def load(name):
        f=ROOT/name
        assert sha256(f.read_bytes()).hexdigest()==ledger['sha256'][name]
        return np.load(f)
    with load('design.npz') as f:
        same(api.AXIS,f['stamps'])
        same(api.NEXT,f['select'])
    for law in ('F','D','FT','DT'):
        records={}
        for tag in [field+s for field in 'GRT' for s in 'CJ']:
            with load(law+tag+'L_potential.npz') as f:
                records[tag]={k:f[k] for k in ['address','mask','policies','cuts','choices','margins']}
        for j in range(24):
            with load('bank/'+law+f'_{j:02d}.npz') as f:
                raw=dict(f)
            sensors=[unpack(raw,k) for k in ('','shift_')]
            for i,field in enumerate('GRT'):
                for index,tag in enumerate(['','shift_']):
                    sensors[index][:,:,4]=raw[tag+'color'][:,None,i,0]
                for rig in 'CJ':
                    verify(sensors,raw,j*40,records[field+rig],rig,ledger['clocks']['L'],
                           ledger['methods'].index('one_guard_dp'),stats)
            del sensors
        print(law,stats,flush=True)
    assert stats==dict(prefixes=23040,packets=46080,replies=92160,single_calls=288)
    frozen=dict(bound=BOUND,source=sha256((ROOT/'recover.py').read_bytes()).hexdigest(),
                packet=sha256((ROOT/'example.npz').read_bytes()).hexdigest(),checks=stats)
    if path.exists():
        record=json.loads(path.read_bytes())
        measured=record.pop('timing')
        assert record==frozen
        print('Portable recovery results matched. Timing is historical.',measured)
    else:
        result=dict(**frozen,timing=rate())
        print(result,flush=True)
        path.write_bytes((json.dumps(result,indent=2)+'\n').encode())


if __name__=='__main__':
    check()
