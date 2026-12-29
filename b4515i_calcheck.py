"""B45.15i NumPy-only development audit independent of training code."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'onset'
CAL='a411fc5429297a3a548cd260cd419d4c2b38e18bb82760c77aca6dd9c12892a5'
NAMES=['fit','linear','root','square','trim','clip','half','soft','strong','median','secant']
ABS=['abs_'+k for k in NAMES]
SIGNED=['aligned_'+k for k in NAMES]
TABLE=ABS+SIGNED+['position','fisher','point','paired']


def model():
    encoded=(ROOT/'calibration.json').read_bytes()
    assert sha256(encoded).hexdigest()==CAL
    record=json.loads(encoded)
    for name,want in record['sha256'].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==want
    return record['model']


def normalized(a):
    slope=a[...,11]
    denom=np.copysign(np.maximum(.4,np.abs(slope)),np.where(slope==0,1.,slope))
    return a[...,:11]/denom[...,None],1.+a[...,12]/(.017*denom)


def values(x,m):
    relative,pos=normalized(x)
    v={k:abs(x[...,i]) for i,k in enumerate(ABS)}
    v.update({k:relative[...,i] for i,k in enumerate(SIGNED)})
    v['position']=pos
    for h,w in zip(['fisher','point','paired'],m['weights']):
        v[h]=sum(relative[...,j+1]*q for j,q in enumerate(w))
    return v


def close(x,y,tol=2.e-11):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0)


def check():
    m=model()
    with np.load(ROOT/'design.npz') as g:
        ids=g['development_seed']
        assert len(np.unique(np.r_[ids,g['seed']]))==1040
    for j in range(8):
        with np.load(ROOT/'dev'/f'prefix_{j:02d}.npz') as d:
            np.testing.assert_array_equal(d['seed'],ids[40*j:40*(j+1)])
            assert d['gray'].shape==(2,40,5,2,120,160)
    with np.load(ROOT/'development.npz') as dev:
        x=dev['x']
    assert x.shape==(2,320,13)
    y=normalized(x)[0][:,:,1:9]
    mu=y.mean((0,1))
    sd=y.std((0,1)).clip(min=1.e-8)
    close(mu,m['mean'])
    close(sd,m['scale'])
    early,late=(y-mu)/sd
    fisher,point,pair=np.asarray(m['weights'])*sd
    covariance=(np.cov(early.T,bias=True)+np.cov(late.T,bias=True))/2
    close(covariance@fisher+.1*fisher,(late-early).mean(0))
    prob=lambda v:1./(1.+np.exp(-v))
    diff=late-early
    close(.05*pair,(diff*prob(-diff@pair)[:,None]).mean(0))
    a=prob(early@point+m['intercept'])
    b=prob(-late@point-m['intercept'])
    close(a.mean(),b.mean())
    close(.05*point,(late*b[:,None]-early*a[:,None]).mean(0)*.5)
    def objective(margin,w):
        return float(np.log1p(np.exp(-margin)).mean()+.025*np.dot(w,w))
    close(m['paired']['objective'],objective(diff@pair,pair))
    close(m['point']['objective'],objective(np.r_[-early@point-m['intercept'],
                                                  late@point+m['intercept']],point))
    evaluated=values(x,m)
    errors={}
    for name in TABLE:
        e,d=evaluated[name]
        z=sorted(set(np.r_[e,d].tolist()))
        options=[z[0]-1.,*[(x+y)/2 for x,y in zip(z,z[1:])],z[-1]+1.]
        middle=.5*(e.mean()+d.mean())
        def cost(q):
            return (int((e>=q).sum())+int((d<q).sum()),abs(middle-q),q)
        loss,_,q=min(map(cost,options))
        errors[name]=loss
        assert loss==m['thresholds'][name]['errors'],name
        close(q,m['thresholds'][name]['cut'])
    bases=ABS[1:]+SIGNED[1:]+['position','fisher']
    assert min(ABS[1:],key=errors.get)==m['absbest']=='abs_clip'
    assert min(bases,key=errors.get)==m['classic']=='fisher'
    assert min(TABLE,key=errors.get)=='aligned_fit'
    print('Verified 320 paired training histories, 3 optimality equations, 26 cutoffs and selections.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    check()
