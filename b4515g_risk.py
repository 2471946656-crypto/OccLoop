"""Where does a one-turn recommendation depend on disallowing a second turn?"""
from pathlib import Path
from hashlib import sha256
import csv
import io
import json
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'turncount'
SCORE='b003c268e31b4da413272a1a9545d9c0f5c34add3f1026baf163f771e0a6c7ae'


def build(report):
    out=[['family','reversals','relation','packets','groups','one_wrong','two_wrong',
          'one_no_true','agree_issued','agree_wrong','one_pair_fixed20','one_pair_harmed20',
          'one_local_fixed20','one_local_harmed20','two_pair_fixed20','two_pair_harmed20',
          'two_local_fixed20','two_local_harmed20','either_issued','either_wrong']]
    for law,entry in report['scores'].items():
        with np.load(ROOT/(law+'_potential.npz')) as a,np.load(ROOT/(law+'_labels.npz')) as y:
            d={k:a[k] for k in ['angular','replies','advice','safe']}
            d.update({k:y[k] for k in ['truth','true_paths','keep','decisions']})
        with np.load(ROOT/'design.npz') as q:
            bins=np.array([int(v).bit_count() for v in q[law+'_patterns']])
        one,two,agree=[d['replies'][...,j] for j in (1,2,5)]
        either=d['advice'][...,2]
        no_true=d['safe']&~((d['angular']&2>0)&d['true_paths']).any(-1)
        assert not ((one>=0)&(two>=0)&(one!=two)).any()
        truth=d['truth']
        states=(one>=0).astype('i1')+2*(two>=0)
        methods=report['methods']
        pred=d['decisions']
        for k in np.unique(bins):
            release=d['keep'][:,None,None]&(bins[None,:,None]==k)
            rows=[]
            for idx,key in enumerate(['neither','one_only','two_only','both']):
                use=release&(states==idx)
                def mistakes(v):
                    return int(((v!=truth)&(v>=0)&use).sum())
                row=[law,int(k),key,int(use.sum()),int(use.any((1,2)).sum()),mistakes(one),mistakes(two),
                     int((use&no_true).sum()),int((use&(agree>=0)).sum()),mistakes(agree)]
                def status(name):
                    return pred[...,methods.index(name),:][use]!=truth[use][:,None]
                for arm in ['one','two']:
                    for p in ['pair','local']:
                        a,b=status(p),status(arm+'_'+p)
                        row.extend(int((z*[19,1]).sum()) for z in (a&~b,~a&b))
                row.extend([int((use&(either>=0)).sum()),mistakes(either)])
                rows.append(row)
            reference=entry['release']['flips'][str(k)]
            assert sum(row[3] for row in rows)==reference['mass']
            assert sum(row[5] for row in rows)==reference['advice']['one']['incorrect']
            assert sum(row[6] for row in rows)==reference['advice']['two']['incorrect']
            for j,name in enumerate(['one_pair','one_local','two_pair','two_local']):
                for i,field in enumerate(['fixed20','harmed20']):
                    assert sum(z[10+2*j+i] for z in rows)==reference['methods'][name][field]
            out.extend(rows)
    return out


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    data=(ROOT/'results.json').read_bytes()
    assert sha256(data).hexdigest()==SCORE
    rows=build(json.loads(data))
    assert len(rows)==105
    content=io.StringIO(newline='')
    csv.writer(content,lineterminator='\n').writerows(rows)
    path=ROOT/'reversals.csv'
    body=content.getvalue().encode('utf-8')
    if not path.exists():
        path.write_bytes(body)
    assert path.read_bytes()==body
    print('Conditional comparison verified on',len(rows)-1,'strata')
