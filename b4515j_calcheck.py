"""NumPy-only check of five sets of estimating equations and 61 score cutoffs."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
import b4515i_calcheck as old

ROOT=Path(__file__).resolve().parent/'b45'/'centering'
CAL='f1879197e56629869f82eb5dba4a840a724c6f82b8b0418a2452dfb30e592053'
EDGE=[f'{f}_{p}' for f in ('global','plane') for p in [10,13,16,19]]+['edge_median']
FITS=['fisher','point','paired','center']
NEW=EDGE+['center8']+[f+k for k in ['_edge','16'] for f in FITS]
FLAT=[f'{k}_{i:02d}' for k in ['signed','absolute'] for i in range(16)]
FLAT+=[k+'_'+h for k in ['signed','absolute'] for h in FITS]+['position','aligned_fit','abs_fit']
close=old.close


def model():
    text=(ROOT/'calibration.json').read_bytes()
    assert sha256(text).hexdigest()==CAL
    info=json.loads(text)
    assert info['source']==old.CAL and len(info['sha256'])==9
    for name,h in info['sha256'].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==h
    return info['model']


def read():
    out=[]
    with np.load(old.ROOT/'design.npz') as f:
        ids=f['development_seed']
    for j in range(8):
        with np.load(ROOT/'dev'/f'edge_{j:02d}.npz') as f:
            np.testing.assert_array_equal(f['seed'],ids[40*j:40*j+40])
            assert f['flat'].shape==(2,40,2,120,160)
            out.append([f['ramp'],f['uniform']])
    ramp,flat=[np.concatenate(v,axis=1) for v in zip(*out)]
    with np.load(old.ROOT/'development.npz') as dev:
        close(ramp[...,:13],dev['x'])
    return ramp,flat


def aligned(a):
    r=np.concatenate([a[...,1:9],a[...,13:]],-1)
    s=a[...,11]
    scale=np.where(s<0,np.minimum(s,-.4),np.maximum(s,.4))
    return r/scale[...,None]


def verify_family(z,f):
    assert f['order']==FITS
    mu=z.mean((0,1))
    sd=z.std((0,1)).clip(min=1.e-8)
    close(mu,f['mean'])
    close(sd,f['scale'])
    early,late=(z-mu)/sd
    fisher,point,pair,anchor=np.asarray(f['weights'])*sd
    covariance=(np.cov(early.T,bias=True)+np.cov(late.T,bias=True))/2
    close(covariance@fisher+.1*fisher,(late-early).mean(0))
    logit=lambda a:1/(1+np.exp(-a))
    penalty=lambda v:.025*v@v
    n=len(late)
    for name,v in [('paired',pair),('center',anchor)]:
        margin=late@v-early@v
        loss=np.logaddexp(0.,-margin).mean()+penalty(v)
        grad=.05*v-(late-early).T@logit(-margin)/n
        if name=='center':
            score=(late@v+early@v)/2
            grad+=(late+early).T@score/(2*n)
            loss+=.5*(score@score)/n
        close(grad,0.)
        close(loss,f[name]['objective'])
        assert f[name]['gradient']<1.e-11
    offset=f['intercept']
    a,b=logit(early@point+offset),logit(-late@point-offset)
    close(a.mean(),b.mean())
    close(.05*point,(late*b[:,None]-early*a[:,None]).mean(0)*.5)
    margin=np.r_[-early@point-offset,late@point+offset]
    close(f['point']['objective'],np.logaddexp(0.,-margin).mean()+penalty(point))
    assert f['point']['gradient']<1.e-11


def scores(a,m,flat=False):
    models=m['models']
    z=aligned(a)
    def learned(v,k):
        return [sum(c*v[...,i] for i,c in enumerate(w)) for w in models[k]['weights']]
    if flat:
        earlier=old.values(a[...,:13],old.model())
        out=[z[...,i] for i in range(16)]+[abs(z[...,i]) for i in range(16)]
        out+=learned(z,'signed')+learned(abs(z),'absolute')
        out+=[earlier[k] for k in ['position','aligned_fit','abs_fit']]
        return dict(zip(FLAT,out,strict=True))
    edge=z[...,8:]
    out=[edge[...,i] for i in range(8)]+[np.median(edge,-1)]
    out+=[learned(z[...,:8],'base')[-1]]
    out+=learned(edge,'edge')+learned(z,'union')
    return dict(zip(NEW,out,strict=True))


def check():
    before=old.model()
    a,b=read()
    m=model()
    z=aligned(a)
    flat=aligned(b)
    for k,v in [('base',z[...,:8]),('edge',z[...,8:]),('union',z),
                ('signed',flat),('absolute',abs(flat))]:
        verify_family(v,m['models'][k])
    close(np.array(m['models']['base']['weights'])[:3],before['weights'])
    for measurements,mode in [(a,'thresholds'),(b,'flat')]:
        s=scores(measurements,m,mode=='flat')
        assert list(s)==list(m[mode])
        for name,(e,d) in s.items():
            cuts=m[mode][name]
            values=sorted(set(np.r_[e,d]))
            t=[values[0]-1.,*[(i+j)/2 for i,j in zip(values,values[1:])],values[-1]+1.]
            center=(e.mean()+d.mean())/2
            low=min((int((e>=c).sum()+(d<c).sum()),abs(center-c),c) for c in t)
            # Independent arithmetic can differ by ulps for saturated tied scores.
            loss=int((e>=cuts['cut']).sum()+(d<cuts['cut']).sum())
            assert loss==cuts['errors']==low[0],(name,loss,low)
            close(cuts['cut'],low[2])
    cost={k:v['errors'] for k,v in m['thresholds'].items()}
    edge=min(EDGE,key=cost.get)
    cost['edge_best']=cost[edge]
    cost['classic']=before['thresholds'][before['classic']]['errors']
    assert m['edge_best']==edge
    assert m['classic_best']==min(['classic','edge_best','fisher_edge','fisher16'],key=cost.get)
    assert m['flat_best']==min(FLAT,key=lambda k:m['flat'][k]['errors'])
    print('20 linear estimators, 61 cutoffs and 3 selections verified.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    check()
