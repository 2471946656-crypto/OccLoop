"""Refit each development fold by a second optimizer and regenerate its gate."""
from pathlib import Path
from hashlib import sha256
import csv,json
import numpy as np
from b4515l_calcheck import NAMES,INPUTS,check_fit,activate,same
from b4515m_calcheck import HASH as PREV
ROOT=Path(__file__).resolve().parent/'b45'/'reference'
FIELDS=['G','T','X']
ARMS=['current','entry_fit','last','plug','memory','reversed','commit','profile','paired','W','U']
FROZEN='a6883c10ae8428dcdb9f6376592494512961b43e7c6ebe112165d5a046d34277'


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def check():
    raw=(ROOT/'calibration.json').read_bytes()
    assert sha256(raw).hexdigest()==FROZEN
    doc=json.loads(raw)
    assert doc['parent']==PREV and doc['rules']==NAMES and doc['arms']==ARMS and doc['fields']==FIELDS
    assert len(doc['sha256'])==10
    for name,v in doc['sha256'].items():
        assert digest(ROOT/name)==v
    with np.load(ROOT/'pilot.npz') as f:
        d={k:f[k] for k in [*INPUTS,'seed','fold','choices']}
    same(d['fold'],np.arange(320)%5)
    assert len(np.unique(d['seed']))==320
    with (ROOT/'pilot.csv').open('r',encoding='utf-8') as f:
        table=list(csv.reader(f))[1:]
    assert len(table)==363
    hit={}
    for i,arm in enumerate(ARMS):
        def get(take):
            return {key:np.concatenate([d[key][k,i,e][take] for e in range(2) for k in range(3)])
                    for key in INPUTS}
        check_fit(get(np.ones(320,bool)),doc['fitted'][arm])
        for j in range(5):
            test=d['fold']==j
            params=check_fit(get(~test))
            pred=1+(activate(get(test),params)>=0).astype(int)
            for k in range(3):
                same(pred.reshape(2,3,64,11)[:,k],d['choices'][k,i][:,test])
        hit[arm]={}
        for k,field in enumerate(FIELDS):
            for j,rule in enumerate(NAMES):
                p=d['choices'][k,i,:,:,j]!=np.array([[1],[2]])
                counts=[int(p[0].sum()),int(p[1].sum()),int(p.sum()),int(np.all(p,0).sum()),
                        *[int(p[:,n::5].sum()) for n in range(5)]]
                row=table[(3*i+k)*11+j]
                assert row[:3]==[arm,field,rule] and list(map(int,row[3:]))==counts
                if rule==('between16' if arm=='W' else 'logit48'):
                    hit[arm][field]=counts[2]
    p,h,k,u=[hit[v] for v in ('paired','memory','current','U')]
    ok=(max(p['T'],p['X'])<180 and min(k['T']-p['T'],k['X']-p['X'],h['X']-p['X'])>=32
        and p['G']-k['G']<=24 and min(u['T']-p['T'],u['X']-p['X'])>=64)
    good=(k['T']-h['T']>=48 and h['T']<160 and h['G']-k['G']<=24 and u['T']-h['T']>=64)
    gate=dict(errors=hit,paired=ok,stable=good,advance='paired' if ok else 'memory' if good else None)
    assert doc['gate']==gate
    print('462 numerical fits, 232320 fold-held choices and 363 rows verified.',gate,flush=True)
    return doc['fitted']


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    check()
