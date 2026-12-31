"""Explain cross-platform floating differences using the original frozen fingerprints.

Reproduce all floating entries from the saved labels and paired differences.
The Linux digest was recorded before any Windows scores were published.
No labeling, prediction, model fitting or selection occurs here.
"""
from hashlib import sha256
from collections import Counter
import sys,json
import numpy as np
from b4517_cloud import ROOT,canonical,nonfloating,sha,BOUND
from b4517_score import compare,upper


def main():
    if not __debug__ or sys.argv[1:] not in ([],['linux'],['windows']):
        raise RuntimeError('Enable assertions and optionally request an exact reference system')
    evidence=json.loads((ROOT/'cross-platform.json').read_bytes())
    reference=evidence['windows']
    result=json.loads((ROOT/'results.json').read_bytes())
    assert BOUND==result['bound']==reference['bound']==evidence['linux']['bound']
    assert sha(ROOT/'results.json')==reference['score']
    files=result.pop('labels')
    fp=lambda body:sha256(canonical(body)).hexdigest()
    assert fp(result)==reference['full_tables']
    counts,delta,example=Counter(),Counter(),{}
    def update(row,name,value,label):
        x=np.asarray(row[name],dtype='f8')
        y=np.asarray(value,dtype='f8')
        assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        counts[label]+=int(x.size)
        if x.tobytes()!=y.tobytes():
            counts[label+'_changed']+=int(np.count_nonzero(x.view('i8')!=y.view('i8')))
            delta[label]=max(delta[label],float(np.max(np.abs(x-y))))
            example.setdefault(label,[x.tolist(),y.tolist()])
            row[name]=value
    with np.load(ROOT/'design.npz') as f:
        keep=f['keep']
    for key,blocks in result['conditions'].items():
        path=ROOT/(key+'_labels.npz')
        assert sha(path)==files[path.name]
        with np.load(path) as f:
            rates=f['target']
            error=f['max_error']
        for part,take in [('release',keep),('all',np.ones(960,bool))]:
            for j,k in enumerate('NAB'):
                slot=blocks[part]['clocks'][k]
                v=rates[take,j]
                update(slot,'ideal_rate_gap',float(abs(v[:,0]-v[:,1]).max()),'rate')
                safety=slot['safety']
                update(safety,'max_error',float(error[take,j].max()),'max_error')
                update(safety,'upper',upper(safety['lost_groups'],int(take.sum())),part+'_upper')
    with np.load(ROOT/'paired.npz') as f:
        effects=f['baseline_minus_candidate'].astype(int)
    for j,(values,row) in enumerate(zip(effects,result['tests'],strict=True)):
        check=compare(values,row['n']//864,j)
        for k,value in check.items():
            if k in ('ci_points','gain_points'):
                update(row,k,value,k)
            else:
                assert row[k]==value
    assert sum(counts[k] for k in counts if not k.endswith('_changed'))==1968
    assert fp(nonfloating(result))==reference['discrete_tables']==evidence['linux']['discrete_tables']
    digest=fp(result)
    body=dict(full_tables=digest,fields=dict(counts),max_absolute=dict(delta),examples=example,
              matches=[k for k in ('windows','linux') if digest==evidence[k]['full_tables']])
    print('B4517_FLOATS',json.dumps(body,sort_keys=True),flush=True)
    if sys.argv[1:]:
        assert sys.argv[1] in body['matches']
    assert all(x<1.e-12 for x in delta.values())


if __name__=='__main__':
    main()
