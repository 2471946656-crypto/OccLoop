"""Verify every development rule independently of the main fitter, without simulation packages."""
from pathlib import Path
from hashlib import sha256
import csv,json
import numpy as np
from b4515l_calcheck import NAMES,INPUTS,check_fit,activate,same,HASH as PARENT

ROOT=Path(__file__).resolve().parent/'b45'/'spectrum'
HASH='b173224b666a53b859ab64d151b3f9e5acfb7ff15dfd29578f82cec1e2115eb7'
ARMS=[k+'_'+m for k in 'LWUN' for m in ['raw','balance','shared']]


def verify():
    raw=(ROOT/'calibration.json').read_bytes()
    assert sha256(raw).hexdigest()==HASH
    doc=json.loads(raw)
    assert doc['parent']==PARENT and doc['names']==NAMES and doc['arms']==ARMS
    for name,h in doc['sha256'].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==h
    with np.load(ROOT/'development.npz') as f:
        d={k:f[k] for k in INPUTS+['seed','fold','choices']}
    same(d['fold'],np.arange(320)%5)
    assert len(np.unique(d['seed']))==320
    with (ROOT/'pilot.csv').open('r',encoding='utf-8') as f:
        table=list(csv.reader(f))[1:]
    assert len(table)==132
    counts={}
    for i,arm in enumerate(ARMS):
        def get(take):
            return {k:d[k][i][:,take].reshape(-1,*d[k].shape[3:]) for k in INPUTS}
        check_fit(get(np.ones(320,bool)),doc['models'][arm])
        for fold in range(5):
            ix=d['fold']==fold
            params=check_fit(get(~ix))
            y=activate(get(ix),params)
            same(1+(y>=0).reshape(2,64,11),d['choices'][i][:,ix])
        for j,name in enumerate(NAMES):
            a=d['choices'][i,:,:,j]!=np.array([[1],[2]])
            row=table[11*i+j]
            assert row[:2]==[arm,name]
            v=[a[0].sum(),a[1].sum(),a.sum(),(a[0]&a[1]).sum(),
               *(a[:,fold::5].sum() for fold in range(5))]
            assert list(map(int,row[2:]))==v
            if name=='logit48':
                counts[arm]=int(a.sum())
    assert counts==doc['oof_errors']
    assert doc['advance']==(counts['L_shared']<160 and counts['U_shared']>=counts['L_shared']+64)
    print('320 development groups, 504 fits, 84480 OOF choices, 132 rows checked.',counts)
    return doc['models']


if __name__=='__main__':
    verify()
