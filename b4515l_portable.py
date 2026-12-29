"""Verify the portable demo on every frozen M trajectory under its own chosen clock."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import importlib.util
from time import perf_counter_ns
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'mosaic'
BOUND='bf1b474e0b5c48aecce09414f185a7cc2a045d25bb8bddd3327532e2b38daab7'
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
    before,after={'C':(0,0),'S':(1,1),'J':(0,1),'R':(1,0)}[rig]
    full=bank[after].copy()
    if before!=after:
        full[:,:,:4]=bank[before][:,:,:4]
    same(full[:,0,:5],full[:,1,:5])
    groups=np.arange(index,index+40)
    first=full[:,0,:5]
    hom=meta['hom']
    width=meta['width']
    cmd=meta['polarity']
    key=controls.index('logit48')
    choices=table['choices'][groups,key]
    for i in range(0,40,8):
        a=slice(i,i+8)
        k,margin=api._plan(first[a],hom[a],width[a,:5],cmd[a,:5],'logit48')
        same(k,choices[a])
        np.testing.assert_allclose(margin,table['local_margins'][groups[a],key-3],atol=1.e-9,rtol=0)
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
            c=controls.index(policy)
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
        for rig in 'CSJR':
            with load(law+rig+'M_potential.npz') as f:
                records[rig]={k:f[k] for k in ['address','mask','policies','cuts','choices','local_margins']}
        for j in range(22):
            with load('bank/'+law+f'_{j:02d}.npz') as f:
                raw=dict(f)
            sensors=[unpack(raw,k) for k in ('','shift_')]
            for index,tag in enumerate(['','shift_']):
                sensors[index][:,:,4]=raw[tag+'mosaic'][:,None]
            for rig,d in records.items():
                verify(sensors,raw,j*40,d,rig,ledger['clocks']['M'],ledger['methods'].index('one_guard_dp'),stats)
            del sensors
        print(law,stats,flush=True)
    assert stats==dict(prefixes=14080,packets=28160,replies=56320,single_calls=192)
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
