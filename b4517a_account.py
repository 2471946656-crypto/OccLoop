"""B45.17a descriptive accounting after the primary tests. No fitting or new tests.

Keep the original strata. Show separately (i) which response column agrees
with the no-readout comparator B, (ii) which exposure actually reversed and
(iii) expected mistakes if the reported status is noisy. None of this
information can change a committed answer.
"""
from hashlib import sha256
from io import StringIO
import csv
import json
import sys
import numpy as np
from b4517a_core import ROOT,LAWS,CODES,PAIRS,MODES,load,digest,bound,path,same

SUMMARY='e6e279cc5997a572aca7b180d871dc42e78a7340b705d405cd166bd2d9472e71'


def write_table(rows,write):
    stream=StringIO()
    table=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    table.writeheader()
    table.writerows(rows)
    data=stream.getvalue().encode()
    name=ROOT/'accounting.csv'
    if write and not name.exists():
        with name.open('xb') as file:
            file.write(data)
    assert name.read_bytes()==data
    print('B4517A_ACCOUNT',len(rows),sha256(data).hexdigest())


def source(law,columns,keep):
    labels=load(ROOT/(law+'_labels.npz'))
    def select(k):
        with np.load(path(law,k,True)) as f:
            return f['policies'][...,columns,:]
    answers=np.concatenate([select(k) for k in range(20)])[keep]
    p,b,g=np.moveaxis(answers,-2,0)
    same(b[...,0],b[...,1])
    y=labels['truth'][keep]
    r=labels['status'][keep]
    twin=labels['different_pixels'][keep]==0
    same(twin[...,0],twin[...,1])
    # Test the pairing certificate across the complete set of twin packets.
    use=twin[...,0]
    same(y[...,0][use],1-y[...,1][use])
    same(r[...,0][use],r[...,1][use])
    same(answers[...,0,:,:][use],answers[...,1,:,:][use])
    return np.stack((y,r,twin,p[...,0],p[...,1],b[...,0],g[...,0],g[...,1]),-1)


def breakdown(pop,mode,block):
    y,r,twin,p0,p1,b,g0,g1=block.astype('i8').T
    assert np.isin(block,[0,1]).all()
    assert not np.any((p0==p1)&(p0!=b))
    bit_weight=1+18*r
    def cost(left,right):
        return (20-bit_weight)*(y^left)+bit_weight*(y^right)
    risk=cost(p0,p1)
    state=np.select([p0==p1,p0==b],['constant','B_on_0'],'B_on_1')
    rows=[]
    for kind in ['constant','B_on_0','B_on_1','total']:
        for status in ((0,1) if kind!='total' else ('all',)):
            use=np.ones(len(y),bool) if kind=='total' else (state==kind)&(r==status)
            def count(x):
                return int(x[use].sum())
            blind=count(b^y)
            err0=count(p0^y)
            err1=count(p1^y)
            dp=count(cost(g0,g1))
            p=count(risk)
            # Every twin contributes exactly one error per pair for any response.
            pairs=count(twin)//2
            assert count(twin)==2*pairs and count(twin*risk)==pairs*20
            assert count(twin*(y^b))==count(twin*(y^p0))==count(twin*(y^p1))==pairs
            assert count(twin*cost(g0,g1))==20*pairs
            rows.append(dict(population=pop,mode=mode,columns=kind,status=status,
                             n=int(use.sum()),twins=pairs,P0=err0,P1=err1,B=blind,
                             P20=p,G20=dp,reading_gain20=20*err0-p,
                             fixed_gain_vs_B20=20*(blind-err0),gain_vs_B20=20*blind-p,
                             gain_vs_G20=dp-p))
    for name in list(rows[0])[4:]:
        assert rows[-1][name]==sum(q[name] for q in rows[:-1])
    return rows


def main(write):
    assert digest(ROOT/'results.json')==SUMMARY
    report=json.loads((ROOT/'results.json').read_bytes())
    key,cfg,grid=bound()
    assert key==report['bound']
    ids=[cfg['policies'].index(CODES[k]) for k in 'PBG']
    data={k:source(k,ids,grid['keep']) for k in LAWS}
    with (ROOT/'contrasts.csv').open(encoding='utf8') as file:
        official={(r['population'],r['mode'],r['candidate'],r['reference']):int(r['net20'])
                  for r in csv.DictReader(file)}
    rows=[]
    for pop,laws in PAIRS.items():
        for mode in MODES:
            sl=slice(0,1) if mode=='normal' else slice(1,5)
            raw=np.concatenate([data[k][:,:,sl] for k in laws]).reshape(-1,8)
            rows.extend(breakdown(pop,mode,raw))
            total=rows[-1]
            for name,metric in [('P0','reading_gain20'),('G','gain_vs_G20'),('B','gain_vs_B20')]:
                assert total[metric]==official[pop,mode,'P',name]
            assert total['reading_gain20']+total['fixed_gain_vs_B20']==total['gain_vs_B20']
    assert len(rows)==28
    write_table(rows,write)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Expect assertions and an optional --write')
    main(bool(sys.argv[1:]))
