"""Analytic and synthetic falsification attempts. No learned component."""
from itertools import permutations
from pathlib import Path
import json
import numpy as np
from b456_clearance import coefficient,match,schedule,decode

ROOT = Path('b45/clearance')


def linear_limits(x,t):
    """Exact V and minimum pair clearance along each linear segment, batch-major."""
    delta = np.diff(x,axis=1)
    v = np.linalg.norm(delta/np.diff(t)[None,:,None,None],axis=-1).max((1,2))
    i,j = np.triu_indices(x.shape[2],1)
    a = x[:,:-1,i]-x[:,:-1,j]
    b = delta[:,:,i]-delta[:,:,j]
    den = np.square(b).sum(3)
    u = np.divide(-(a*b).sum(3),den,out=np.zeros_like(den),where=den>0).clip(0.,1.)
    d = np.linalg.norm(a+u[:,:,:,None]*b,axis=-1).min((1,2))
    return v,d


def check_gap(left,right,numerator):
    """Compare against every wrong permutation when true labels are in array order."""
    n = left.shape[1]
    wrong = np.array(list(permutations(range(n)))[1:])
    moved = (wrong!=np.arange(n)).sum(1)
    real = np.square(left-right).sum((1,2))
    cost = np.square(left[:,None]-right[:,wrong]).sum((2,3))
    gap = cost-real[:,None]
    assert (gap[numerator>0]>0).all(), 'failed strict assignment test'
    slack = gap/moved[None,:]-numerator[:,None]
    scale = np.maximum(np.maximum(cost,real[:,None]),1.)
    assert (slack>=-1.e-10*scale).all(),float(slack.min())
    return float(slack.min()),int(slack.size)


def polygon(n,angle,d=1.):
    theta = 2*np.pi*np.arange(n)/n+np.asarray(angle)[...,None]
    return np.stack([np.cos(theta),np.sin(theta)],axis=-1)*d/(2*np.sin(np.pi/n))


def sharpness():
    rows = []
    for n in range(2,65):
        c = coefficient(n)
        a = polygon(n,0.)
        same = polygon(n,np.pi/n)
        other = polygon(n,-np.pi/n)
        coincidence = np.abs(same-np.roll(other,-1,axis=0)).max()
        assert coincidence < 1.e-12
        z = {}
        for factor in [.999999,1.,1.000001]:
            b = polygon(n,factor*np.pi/n)
            p = match(a,b)
            delta = (np.square(a-np.roll(b,1,axis=0)).sum()-np.square(a-b).sum())/n
            if factor<1:
                assert np.array_equal(p,np.arange(n))
                assert delta+1.e-11 >= c*(1.-factor**2)
            elif factor>1:
                assert np.array_equal(p,np.roll(np.arange(n),1))
            else:
                assert abs(delta)<1.e-12
                assert schedule([0.,1.],n,c,1.)['status']=='insufficient_grid'
            z[str(factor)] = float(delta)
        rows.append(dict(n=n,c=c,endpoint=coefficient(n,'endpoint'),gaps=z,
                         max_coordinate_difference=float(coincidence)))
    return rows


def modes():
    count = 0
    worst = 1.
    for k in range(2,1025):
        theta = np.arange(1,k)*np.pi/k
        c = coefficient(k)
        w = 2*c*np.sin(theta)
        scale = w/np.sin(w)
        z = c/scale
        residual = np.cos(w)**2-np.abs(1-z+z*np.exp(2j*theta))**2
        assert w.max()<=np.pi/2+1.e-12 and residual.min()>=-1.e-12
        worst = min(worst,float(residual.min()))
        count += len(theta)
    return dict(modes=count,min_squared_slack=worst)


def irregular(n,dim):
    # Both well-spaced and densely interacting paths. Random turns between segments.
    rng = np.random.default_rng([45601,n,dim])
    p = 3000
    t = np.array([0.,.09,.26,.38,.72,.83,1.])
    origin = rng.normal(size=(p,n,dim))
    velocity = rng.normal(size=(p,len(t)-1,n,dim))
    velocity /= np.linalg.norm(velocity,axis=3,keepdims=True)
    initial = np.linalg.norm(origin-np.roll(origin,1,axis=1),axis=2).min(1)
    nominal = initial*rng.uniform(.04,.95,p)
    velocity *= (rng.uniform(.4,1.,(p,len(t)-1,n,1))*nominal[:,None,None,None])
    increments = velocity*np.diff(t)[None,:,None,None]
    x = np.concatenate([origin[:,None],origin[:,None]+np.cumsum(increments,axis=1)],axis=1)
    speed,dist = linear_limits(x,t)
    c = coefficient(n)
    guard = (speed<c*dist)
    eps = rng.uniform(0.,.04,p)*dist
    noisy = (speed+2*eps<c*(dist-2*eps))
    noise = rng.normal(size=(p,2,n,dim))
    noise *= eps[:,None,None,None]/np.linalg.norm(noise,axis=-1,keepdims=True)
    info = dict(count=p,sharp=int(guard.sum()),half=int((speed<.5*dist).sum()),
                endpoint=int((speed<coefficient(n,'endpoint')*dist).sum()),noisy=int(noisy.sum()))
    for label,xx,d,v in [('exact',x[:,[0,-1]],dist,speed),
                          ('error',x[:,[0,-1]]+noise,dist-2*eps,speed+2*eps)]:
        # The quantitative bound is checked even when its right hand side is negative.
        total = 0
        minimum = np.inf
        for i in range(0,p,64):
            batch = slice(i,i+64)
            lo,count = check_gap(xx[batch,0],xx[batch,1],c*d[batch]**2-v[batch]**2/c)
            total += count
            minimum = min(minimum,lo)
        info[label] = dict(min_slack=float(minimum),comparisons=total)
    return info


def example():
    params = dict(n=3,speed=.59,spacing=1.,error=.003,bad=1,lost=0,
                  times=np.round(np.arange(13)*.1,2).tolist())
    policy = schedule(**params)
    t = np.array(policy['times'])
    radius = 1/(2*np.sin(np.pi/3))
    truth = polygon(3,t*params['speed']/radius)
    order = np.array([[0,1,2],[2,0,1],[0,2,1],[1,2,0],[2,1,0]])
    sets = np.take_along_axis(truth,order[:,:,None],axis=1)
    sets[2] = polygon(3,-.8)
    received = dict(params)
    received.pop('n')
    received.update(times=t.tolist(),positions=sets.tolist())
    result = decode(**received)
    assert result['exit_to_entry']==order[-1].tolist()
    return params,received,result


if __name__=='__main__':
    stats = dict(polygons=sharpness(),modes=modes(),
                 irregular={f'{n}_{d}':irregular(n,d) for n in range(2,6) for d in [2,3]})
    grid,received,answer = example()
    for name,obj in [('grid',grid),('received',received),('example',answer),('geometry',stats)]:
        (ROOT/(name+'.json')).write_text(json.dumps(obj,indent=1)+'\n',encoding='utf8')
