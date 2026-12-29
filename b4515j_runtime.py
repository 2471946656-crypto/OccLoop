"""One history at a time. No calibration, label files, old project modules or image libraries."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import time
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'centering'
BOUND='8107d4bca3e37ff12cba8d3a30e08db25c3c7c84c7136ef8cd3477450404f9f1'


def read_demo():
    target=importlib.util.spec_from_file_location('example',ROOT/'sampler.py')
    demo=importlib.util.module_from_spec(target)
    target.loader.exec_module(demo)
    return demo


def verified(manifest,key):
    p=ROOT/key
    assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[key]
    return np.load(p,allow_pickle=False)


def packets(shard,times):
    """Decode just five pairs of the first world into contiguous single histories."""
    counts=shard['counts']
    assert counts.shape==(40,2,11,2)
    ids=shard['index']
    signal=shard['pixels']
    start=0
    for i in range(40):
        c=counts[i,0,:5].flatten()
        sl=slice(start,start+int(c.sum()))
        a=np.zeros((10,19200),dtype=np.uint8)
        a[np.repeat(np.arange(10),c),ids[sl]]=signal[sl]
        start+=int(counts[i].sum())
        yield dict(gray=a.reshape(5,2,120,160),hom=shard['hom'][i].copy(),
                   width=shard['width'][i,:5].copy(),polarity=shard['polarity'][i,:5].copy(),
                   times=times.copy())
    assert start==len(signal)==len(ids)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--record',action='store_true',help='Store a first run in an empty copy')
    args=parser.parse_args()
    out=ROOT/'runtime.json'
    if args.record and out.exists():
        raise FileExistsError('Keep the first timing record')
    demo=read_demo()
    lock=(ROOT/'bound.json').read_bytes()
    assert hashlib.sha256(lock).hexdigest()==BOUND
    record=json.loads(lock)
    manifest=record['sha256']
    score_index=[record['clocks'].index(name) for name in demo.MODELS]
    assert list(demo.MODELS)==['fisher16','point16','paired16','center16']
    with verified(manifest,'design.npz') as f:
        times=f['stamps'][:5]
        ids=f['seed']
    with np.load(ROOT/'prefix.npz') as f:
        packet=dict(f)
    for _ in range(20):
        demo.decide(**packet)
    timing=[]
    error=0.
    for condition in ['F','D','FT','DT']:
        with verified(manifest,condition+'_potential.npz') as f:
            a=f['features']
            scale=np.where(a[:,11]>=0,1.,-1.)/np.maximum(.4,abs(a[:,11]))
            target=np.column_stack([a[:,1:9],f['extra']])*scale[:,None]
            reference=f['choices'][:,score_index]
        for j in range(18):
            with verified(manifest,'bank/'+condition+f'_{j:02d}.npz') as f:
                same_ids=f['seed']
                for t,x in enumerate(packets(f,times)):
                    i=40*j+t
                    assert ids[i]==same_ids[t]
                    begin=time.perf_counter_ns()
                    y=demo.decide(**x)
                    timing.append(time.perf_counter_ns()-begin)
                    z=demo.features(**x)
                    error=max(error,float(np.max(abs(z-target[i]))))
                    assert error<1.e-10
                    for column,(policy,(v,threshold)) in enumerate(demo.MODELS.items()):
                        k=1+int(np.dot(z,v)>=threshold)
                        assert k==reference[i,column]
                        if policy=='center16':
                            assert y['policy']==policy and y['clock']=='NAB'[k]
                            assert y['supplements_s']==[[.375,.75,1.25],[.75,1.25,1.625]][k-1]
                            assert abs(y['score']-np.dot(target[i],v))<1.e-10
        print(condition,len(timing),'single-prefix decisions verified',flush=True)
    assert len(timing)==2880
    stats=dict(bound=BOUND,histories=len(timing),policies=list(demo.MODELS),
               warmup=20,policy='center16',commands_equal=2880,feature_decisions_equal=4*len(timing))
    p=np.percentile(timing,[50,95,99])/1.e6
    run=dict(**stats,feature_max_error=error,milliseconds=dict(zip(['p50','p95','p99'],p.tolist())))
    print(run)
    if args.record:
        with out.open('x',encoding='utf8',newline='\n') as stream:
            stream.write(json.dumps(run,indent=2)+'\n')
    if out.exists():
        old=json.loads(out.read_bytes())
        assert all(old[k]==v for k,v in stats.items())
        assert 0<=old['feature_max_error']<1.e-10
        t=old['milliseconds']
        assert 0<t['p50']<=t['p95']<=t['p99']


if __name__=='__main__':
    main()
