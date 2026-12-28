"""Construct sharp ambiguous pairs and try to falsify the cost-gap inequality."""
import json
from itertools import permutations
import numpy as np

from b458_spectral import ROOT
from b458_bound import constants,limit,cost_gap
from b456_clearance import schedule,match
from b456_geometry import polygon,linear_limits,check_gap


def twin(n,eps,sign,ratio=1.):
    """D=1. Observations at both ends. Positive sign reaches slot j+1 on a tie."""
    theta = np.pi/n
    s = np.sin(theta)
    critical,c,v = constants(n,1.,eps)
    delta = np.arcsin(2*s*min(eps,critical))
    true = polygon(n,sign*np.array([delta,delta+2*s*c*ratio]))
    obs = polygon(n,sign*np.array([0.,2*delta+2*s*c*ratio]))*np.cos(delta)
    return true,obs


def poles():
    out = []
    for n in range(2,65):
        critical = 1/(4*np.cos(np.pi/(2*n)))
        for fraction in [0.,.01,.1,.25,.50,.80,.95,.99,1.]:
            e = float(fraction*critical)
            if fraction==1:
                e = constants(n,1.,0.)[0]
            vp,a = twin(n,e,1)
            vm,b = twin(n,e,-1)
            np.testing.assert_allclose(a[0],b[0],atol=1.e-12)
            np.testing.assert_allclose(a[1],np.roll(b[1],-1,axis=0),atol=1.e-12)
            for actual,x in [(vp,a),(vm,b)]:
                np.testing.assert_allclose(np.linalg.norm(actual-x,axis=2),e,atol=1.e-12)
            if fraction==1:
                np.testing.assert_allclose(vp[0],vp[1],atol=1.e-12)
                np.testing.assert_allclose(vm[0],vm[1],atol=1.e-12)
            value = limit(n,1.,e)
            row = dict(n=n,relative=fraction,max_travel=value)
            if fraction<1:
                for factor in [.9999,1.,1.0001]:
                    real,x = twin(n,e,1,factor)
                    np.testing.assert_allclose(np.linalg.norm(real-x,axis=2),e,atol=1.e-12)
                    difference = (np.square(x[0]-np.roll(x[1],1,axis=0)).sum()
                                  -np.square(x[0]-x[1]).sum())/n
                    predicted = cost_gap(n,1.,e,value*factor)
                    assert difference+1.e-11>=predicted
                    if factor==1:
                        assert abs(difference)<1.e-11
                    else:
                        target = np.arange(n) if factor<1 else np.roll(np.arange(n),1)
                        np.testing.assert_array_equal(match(*x),target)
                    row[str(factor)] = dict(actual=float(difference),lower=predicted)
            out.append(row)
    return out


def worst_direction(x,eps):
    # For each trajectory take its closest incorrect permutation and
    # alternately minimize its cost difference over the two endpoint balls.
    n = x.shape[2]
    wrong = np.array(list(permutations(range(n)))[1:])
    a,b = x[:,0],x[:,-1]
    ease = np.square(a[:,None]-b[:,wrong]).sum((2,3))
    p = wrong[ease.argmin(1)]
    inv = p.argsort(1)
    def force(y,order):
        g = np.take_along_axis(y,order[:,:,None],axis=1)-y
        size = np.linalg.norm(g,axis=2,keepdims=True)
        return eps[:,None,None]*np.divide(g,size,out=np.zeros_like(g),where=size>0)
    left,right = a,b
    for _ in range(10):
        left = a+force(right,p)
        right = b+force(left,inv)
    return np.stack([left,right],axis=1)


def stress(n,dim,count=2000):
    rng = np.random.default_rng([45801,n,dim])
    t = np.array([0.,.13,.24,.5,.58,.91,1.])
    start = rng.normal(size=(count,n,dim))
    i,j = np.triu_indices(n,1)
    d0 = np.linalg.norm(start[:,i]-start[:,j],axis=2).min(1)
    vel = rng.normal(size=(count,len(t)-1,n,dim))
    vel /= np.linalg.norm(vel,axis=3,keepdims=True)
    length = rng.uniform(.01,.90,count)*d0
    vel *= length[:,None,None,None]*rng.uniform(.5,1.,vel.shape[:-1]+(1,))
    dx = (vel*np.diff(t)[None,:,None,None]).cumsum(1)
    x = np.concatenate([start[:,None],start[:,None]+dx],axis=1)
    travel,d = linear_limits(x,t)
    eps = d*constants(n,1.,0.)[0]*rng.uniform(.001,.999,count)
    val = np.array([cost_gap(n,r,e,l) for r,e,l in zip(d,eps,travel)])
    old = travel+2*eps < constants(n,1.,0.)[1]*(d-2*eps)
    assert ((~old)|(val>0)).all()
    noise = rng.normal(size=(count,2,n,dim))
    noise *= eps[:,None,None,None]/np.linalg.norm(noise,axis=3,keepdims=True)
    samples = dict(random=x[:,[0,-1]]+noise,
                   targeted=np.concatenate([worst_direction(x[k:k+64],eps[k:k+64])
                                            for k in range(0,count,64)]))
    results = dict(total=count,sharp=int((val>0).sum()),conservative=int(old.sum()))
    for name,y in samples.items():
        error = np.linalg.norm(y-x[:,[0,-1]],axis=-1)
        assert (error<=eps[:,None,None]+1.e-12).all()
        slack_min,checked,wrong,inside = np.inf,0,0,0
        for k in range(0,count,64):
            q = slice(k,k+64)
            slack,comparisons = check_gap(y[q,0],y[q,1],val[q])
            slack_min = min(slack_min,slack)
            checked += comparisons
        for pair,lower in zip(y,val):
            if not np.array_equal(match(*pair),np.arange(n)):
                wrong += 1
                inside += int(lower>0)
        assert not inside
        results[name] = dict(min_slack=slack_min,permutations=checked,
                             wrong_total=wrong,wrong_within_sharp=inside)
    return results


def budgets():
    rows = []
    for gap in range(1,91):
        t = np.arange(gap+1)/10
        row = dict(ticks=gap)
        for rule in ('half','endpoint','sharp','bounded'):
            entry = schedule(t,3,.16,.38,.020,1,0,rule)
            row[rule] = entry['interiors']
        assert row['bounded']<=row['sharp']<=row['endpoint']<=row['half']
        rows.append(row)
    return rows


if __name__=='__main__':
    tests = poles()
    stats = {f'{n}_{dim}':stress(n,dim) for n in range(2,6) for dim in [2,3]}
    for key,obj in [('poles',tests),('stress',stats),('budgets',budgets())]:
        (ROOT/(key+'.json')).write_text(json.dumps(obj,indent=1)+'\n',encoding='utf8')
    print('verified',len(tests),'regular cases and',sum(s['total'] for s in stats.values()),'irregular cases')
