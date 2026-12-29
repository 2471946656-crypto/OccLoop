"""Independent fit, OOF and threshold audit using NumPy and the published measurements."""
import csv,json
from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'mosaic'
HASH='75393313cac14b60290565e2c1e999db31f499ca0f1cbeec067cc0c817f1f123'
NAMES='mean median plane13 weighted fisher16 fisher48 logit48 unprojected view0 view1 between16'.split()
ARMS=['whole','mosaic','flat']
INPUTS=['level','precision','raw','raw_precision','between','b']
same=np.testing.assert_array_equal


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-7,atol=5.e-8)


def columns(obs):
    t,p=obs['level'],obs['precision']
    num=np.einsum('ni,ni->n',t,p)
    first=np.stack([np.sum(t,1)/16,np.sort(t,axis=1)[:,7:9].mean(1),
                    (t[:,10]+t[:,11])/2,num/np.maximum(np.sum(p,1),1.e-12)],axis=1)
    def expand(level,power):
        z=np.log(1+power)
        return np.hstack((level,z,level*z-z/2))
    x=expand(t,p)
    y=expand(obs['raw'],obs['raw_precision'])
    return first,[t,x,x,y,x[:,np.arange(0,48,2)],x[:,np.arange(1,48,2)],obs['between']]


def activate(obs,params):
    fixed,fields=columns(obs)
    learned=[x@params[name]['weights']-params[name]['cut']
             for name,x in zip(NAMES[4:],fields,strict=True)]
    return np.column_stack([fixed-.5,*learned])


def irls(x):
    n,d=x.shape
    z=np.c_[x,np.ones(n)]
    y=np.arange(n)>=n//2
    penalty=np.sqrt(n*.05)*np.eye(d+1)[:d]
    w=np.zeros(d+1)
    for _ in range(50):
        score=z@w
        a=np.exp(-np.logaddexp(0.,-score))
        scale=np.sqrt(a*(1-a)).clip(min=1.e-12)
        rhs=scale*score+(y-a)/scale
        cand=np.linalg.lstsq(np.vstack([scale[:,None]*z,penalty]),np.r_[rhs,np.zeros(d)],rcond=None)[0]
        if np.max(np.abs(cand-w))<2.e-11:
            return cand
        w=cand
    raise ArithmeticError('IRLS failed')


def check_fit(obs,known=None):
    xs=columns(obs)[1]
    result={}
    for j,(name,x) in enumerate(zip(NAMES[4:],xs,strict=True)):
        n=len(x)
        std=np.sqrt(np.var(x,axis=0)).clip(min=1.e-8)
        z=(x-x.mean(0))/std
        a,b=np.split(z,2)
        if j in (0,1,6):
            s=(np.cov(a.T,bias=True)+np.cov(b.T,bias=True))*.5
            v=np.linalg.lstsq(s+np.eye(s.shape[0])*.1,b.mean(0)-a.mean(0),rcond=None)[0]
        else:
            w=irls(z)
            v=w[:-1]
            if known is not None:
                close(w[-1],known[name]['diagnostic']['intercept'])
                assert known[name]['diagnostic']['gradient']<1.e-11
        pred=x@(v/std)
        values=np.unique(pred)
        cuts=np.r_[values[0]-1,(values[1:]+values[:-1])/2,values[-1]+1]
        err=np.sum((pred[:,None]>=cuts[None])!=(np.arange(n)>=n//2)[:,None],axis=0)
        center=pred.mean()
        ix=min(range(len(cuts)),key=lambda i:(err[i],abs(cuts[i]-center),cuts[i]))
        result[name]=dict(cut=cuts[ix],weights=v/std)
        if known is not None:
            close(known[name]['mean'],x.mean(0))
            close(known[name]['scale'],std)
            close(known[name]['weights'],v/std)
            close(known[name]['cut'],cuts[ix])
            assert known[name]['errors']==err[ix]
    return result


def verify():
    raw=(ROOT/'calibration.json').read_bytes()
    assert sha256(raw).hexdigest()==HASH
    doc=json.loads(raw)
    assert doc['names']==NAMES and doc['arms']==ARMS
    for name,h in doc['sha256'].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==h
    with np.load(ROOT/'development.npz') as f:
        d={k:f[k] for k in INPUTS+['seed','fold','choices']}
    same(d['fold'],np.arange(320)%5)
    assert len(np.unique(d['seed']))==320
    with (ROOT/'pilot.csv').open('r',encoding='utf-8') as f:
        table=list(csv.reader(f))[1:]
    assert len(table)==33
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
    assert doc['advance']==(counts['mosaic']<160 and counts['flat']>=counts['mosaic']+64)
    print('320 development groups, 126 fits, 21120 OOF choices, 33 rows checked.',counts)
    return doc['models']


if __name__=='__main__':
    verify()
