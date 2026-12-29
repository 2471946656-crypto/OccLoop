"""B45.15l post-score diagnostic. Count offsetting changes hidden by corner totals."""
import csv,io,json
from hashlib import sha256
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'mosaic'
SCORE='35ed024e1153d338f2f015c4bc78181f0c4b25715e0d3cc66345e1454214a1c8'


def load(key,doc,bound,method,col):
    x,y=key+'_potential.npz',key+'_labels.npz'
    assert sha256((ROOT/x).read_bytes()).hexdigest()==bound['sha256'][x]
    assert sha256((ROOT/y).read_bytes()).hexdigest()==doc['labels'][y]
    with np.load(ROOT/y) as lab,np.load(ROOT/x) as f:
        choice=f['choices'][:,col]
        truth=lab['truth']
        values=f['policies'][:,:,:,method,:]
        masks=f['mask']
        query=f['address']
        extra={k:f[k] for k in ['center','reading','cuts','policies']}
    assert truth.shape==values.shape[:-1]==masks.shape==query.shape
    assert (truth==truth[:,:1]).all() and np.isin(choice,[1,2]).all()
    return choice,truth,values,masks,query,extra


def audit():
    assert __debug__
    data=(ROOT/'results.json').read_bytes()
    assert sha256(data).hexdigest()==SCORE
    doc=json.loads(data)
    data=(ROOT/'bound.json').read_bytes()
    assert sha256(data).hexdigest()==doc['bound']
    bound=json.loads(data)
    assert sha256((ROOT/'design.npz').read_bytes()).hexdigest()==bound['sha256']['design.npz']
    with np.load(ROOT/'design.npz') as grid:
        release=grid['keep']
    method=doc['methods'].index('one_guard_dp')
    cols=[doc['controllers'][s].index(k) for s,k in [('W','between16'),('M','logit48')]]
    comparisons=[('W','W','W','M'),('M','W','M','M'),('W','W','M','W'),('W','M','M','M'),
                 ('W','W','M','M')]+[(k,'W',k,'M') for k in 'NAB']
    # Name pairs = timing policy, decoder input. W/M choices use different sensors.
    rows=[['split','imaging','clock0','image0','clock1','image1','decisions',
           'different_clock','different_query_slot','different_mask','different_if_report_one',
           'wrong0','wrong1','rescued','damaged','both_wrong','both_correct']]
    for optics,laws in [('normal',['F','D']),('degraded',['FT','DT'])]:
        diagnostic={}
        sums={(s,*c):np.zeros(11,dtype=np.int64) for s in ('release','all') for c in comparisons}
        for law in laws:
            for state in 'CSJR':
                key=law+state
                a,b=(load(key+k,doc,bound,method,j) for k,j in zip('WM',cols,strict=True))
                np.testing.assert_array_equal(a[1],b[1])
                # Verify that the sensor swap actually changes the entry measurements.
                for name,x in a[-1].items():
                    y=b[-1][name]
                    if name in ['center','reading']:
                        outside=[j for j in range(9) if j!=4]
                        np.testing.assert_allclose(x[:,:,:,outside],y[:,:,:,outside],rtol=0.,atol=1.e-11)
                        x,y=x[:,:,:,4],y[:,:,:,4]
                    changed=(x!=y).reshape(len(release),3,2,-1).any(-1)
                    diagnostic[name]=diagnostic.get(name,0)+int(changed.sum())
                truth=a[1][:,0]
                ix=np.arange(len(release))
                clocks=dict(W=a[0],M=b[0],**{k:np.full_like(a[0],r) for r,k in enumerate('NAB')})
                def select(slot,sensor):
                    clock=clocks[slot]
                    values,masks,address=[v[ix,clock] for v in (a if sensor=='W' else b)[2:5]]
                    return clock[:,None],address,masks,values[...,1],values[...,0]!=truth
                for split,take in [('release',release),('all',np.ones_like(release))]:
                    check=np.array([select(t,j)[-1][take].sum() for j in 'WM' for t in 'WM'])
                    np.testing.assert_array_equal(check,doc['corners'][key][split])
                    for c in comparisons:
                        left=select(*c[:2])
                        right=select(*c[2:])
                        changes=[np.broadcast_to(x!=y,truth.shape)
                                 for x,y in zip(left[:4],right[:4],strict=True)]
                        e,f=left[-1],right[-1]
                        counts=[x[take].sum() for x in [*changes,e,f,e&~f,f&~e,e&f,~(e|f)]]
                        sums[(split,*c)]+=np.array([2*take.sum(),*counts],np.int64)
        print(optics,'fixed clock packets changed out of',len(release)*48,diagnostic)
        for (split,*c),values in sums.items():
            n,changed,slot,mask,reverse,e,f,r,d,both,ok=values
            assert n==r+d+both+ok and e==r+both and f==d+both
            if c[0]==c[2]:
                assert changed==0
            rows.append([split,optics,*c,*values])
            if split=='release':
                print(optics,''.join(c),list(map(int,values)))
    buf=io.StringIO()
    csv.writer(buf,lineterminator='\n').writerows(rows)
    raw=buf.getvalue().encode()
    dst=ROOT/'changes.csv'
    if dst.exists():
        assert raw==dst.read_bytes()
    else:
        dst.write_bytes(raw)


if __name__=='__main__':
    audit()
