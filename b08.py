"""Causal decisions on precomputed potential RGB observations."""
from pathlib import Path
import csv
import json
import numpy as np
from b07 import P, soft

ROOT = Path('b08')


def sensor(start):
    with np.load(ROOT/f'{start}.npz') as f:
        frames,truth,roi = f['frames'],f['truth'],f['roi']
    assert np.all(frames[:,2:4]==frames[:1,2:4])
    def patches(k):
        return np.stack([frames[:,k,y-2:y+2,x-2:x+2] for x,y in roi[k//4,k%2]],1).astype(float)
    ref = patches(1).mean((2,3))
    clean = np.stack([patches(k) for k in (5,4,5)],1)
    values,probes = [],[]
    for i,arr in enumerate(clean):
        g = np.random.default_rng(start+i+100000)
        sigma = g.uniform(10,24,3)
        if start>=62000:
            sigma = np.array([g.uniform(18,38),g.uniform(5,14),g.uniform(32,48)])
            if g.random()<.5:
                sigma[1:] = sigma[1:][::-1]
        # A flat-field sample from each candidate camera, no part pixels.
        probes.append(g.normal(size=(2,24))*sigma[1:,None])
        noisy = arr+g.normal(size=arr.shape)*sigma[:,None,None,None,None]
        if start==63000:
            # Impulsive local reflections, absent on calibration samples.
            mask = g.random(arr.shape[:-1])<.12
            noisy[mask] += 110
        values.append(noisy.round().clip(0,255))
    obs = np.array(values)
    probe = np.array(probes)
    np.savez_compressed(ROOT/f'sensor{start}.npz',rgb=obs.astype('uint8'),probe=probe)
    y = (truth[:,None]==P).all(2).argmax(1)
    return ref,obs,probe,y


def estimate(rgb,trim):
    pixels = rgb.reshape(len(rgb),3,16,3)
    if trim:
        pixels = np.sort(pixels,axis=2)[:,:,3:-3]
    return pixels.mean(2),np.maximum(1,pixels.var(2,ddof=1).mean((1,2))/(5 if trim else 16))


def posterior(ref,mean,var):
    delta = mean[:,P]-ref[:,None]
    return soft(-.5*(delta**2).sum((2,3))/var[:,None])


def features(p,v):
    a,b,c = np.sort(p)[:,-3:].T
    u = 1-c
    h = -(p*np.log(p.clip(1e-20))).sum(1)
    return np.column_stack([np.ones(len(p)),u,b,a,h,u*u,h*h,np.log(v),u*np.log(v)])


def options(dataset,trim=False):
    ref,obs,probe,y = dataset
    m,v = estimate(obs[:,0],trim)
    pre = posterior(ref,m,v)
    z = features(pre,v)
    designs,posts,cal = [],[pre],[z]
    for j in [1,2]:
        predicted = np.mean(probe[:,j-1]**2,1)/16
        fraction = v/(v+predicted)
        designs.append(np.column_stack([z,z*fraction[:,None],z*fraction[:,None]**2]))
        # Offline counterfactual predictions. Only the selected row enters release.
        m2,v2 = estimate(obs[:,j],trim)
        joint = 1/(1/v+1/v2)
        p = posterior(ref,(m/v[:,None,None]+m2/v2[:,None,None])*joint[:,None,None],joint)
        posts.append(p)
        cal.append(features(p,joint))
    return np.stack(designs,1),np.stack(posts,1),np.stack(cal,1),y


def ridge(x,y):
    a = x.reshape(-1,x.shape[-1])
    return np.linalg.solve(a.T@a+.5*np.eye(a.shape[1]),a.T@y.ravel())


def learn(train):
    x,p,z,y = train
    wrong = (p.argmax(2)!=y[:,None]).astype(float)
    return ridge(x,wrong[:,:1]-wrong[:,1:]),ridge(z,wrong)


def scores(data,weights,method):
    x,p,z,_ = data
    gain = x[:,:,10] if method in ('rule','cal_only') else x@weights[0]
    risk = 1-p.max(2) if method in ('rule','act_only') else (z@weights[1]).clip(0,1)
    if method=='guard':
        # Rank the cameras by measured precision. A bounded learned factor
        # can change when to query but cannot reverse camera ordering.
        base = x[:,:,10]
        choice = base.argmax(1)
        correction = gain[np.arange(len(x)),choice].clip(-.25,.25)
        gain = base*(1+correction[:,None])
    return gain,risk


def gate(value,cut,remaining,slots):
    return remaining>0 and (remaining==slots or value>=cut)


def stream(gain,risk,qcut,rcut):
    rows = []
    for i,g in enumerate(gain):
        slots = 10-i%10
        if slots==10:
            budget,quota = 5,8
        action = 1+int(g.argmax()) if gate(g.max(),qcut,budget,slots) else 0
        budget -= int(action!=0)
        r = risk[i,action]
        accept = gate(-r,-rcut,quota,slots)
        quota -= int(accept)
        rows.append((action,int(accept),r))
    return np.array(rows).T


def tune(data,w,method):
    g,r = scores(data,w,method)
    _,p,_,y = data
    wrong = p.argmax(2)!=y[:,None]
    candidates = []
    for q in np.quantile(g.max(1),[.3,.4,.5,.6,.7]):
        for t in np.quantile(r,[.6,.7,.8,.9,.95]):
            a,k,_ = stream(g,r,q,t)
            err = wrong[np.arange(len(y)),a.astype(int)]
            candidates.append(((err@k,err.sum()),(q,t)))
    return min(candidates,key=lambda pair:pair[0])[1]


def run(start,trim=False):
    tag = str(start)+('_trim' if trim else '')
    training,dev,test = [options(sensor(s),trim) for s in [60000,61000,start]]
    weights = learn(training)
    np.savez(ROOT/f'weights{int(trim)}.npz',gain=weights[0],risk=weights[1])
    _,p,_,y = test
    stats,errors = {},{}
    with (ROOT/f'{tag}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','method','truth','query','release','risk','prediction','preview'])
        for method in ['rule','learned','act_only','cal_only','guard']:
            cuts = tune(dev,weights,method)
            g,r = scores(test,weights,method)
            a,k,risk = stream(g,r,*cuts)
            a = a.astype(int)
            pred = p[np.arange(len(y)),a].argmax(1)
            preview = p[:,0].argmax(1)
            err = pred!=y
            errors[method] = (err*k).reshape(-1,10).sum(1)
            stats[method] = dict(cuts=cuts,actions=np.bincount(a,minlength=3).tolist(),
                wrong=int(err@k),all_wrong=int(err.sum()),preview_wrong=int((preview!=y).sum()),
                brier=float(np.mean((err-risk)**2)),mean_risk=float(risk.mean()))
            writer.writerows(zip(np.arange(start,start+len(y)),[method]*len(y),y,a,k.astype(int),risk,pred,preview))
    diff = errors['rule']-errors['learned']
    draws = np.random.default_rng(88).choice(diff,(10000,len(diff)))
    stats['ci'] = np.percentile(draws.mean(1)/8,[2.5,97.5]).tolist()
    delta = errors['rule']-errors['guard']
    stats['guard_ci'] = np.percentile(np.random.default_rng(88).choice(
        delta,(10000,len(delta))).mean(1)/8,[2.5,97.5]).tolist()
    (ROOT/f'{tag}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(tag,[(k,s['wrong'],s['actions'],round(s['brier'],4),s['all_wrong'],s['preview_wrong']) for k,s in stats.items() if isinstance(s,dict)],stats['ci'],stats['guard_ci'])


if __name__=='__main__':
    run(62000)
    run(63000)
    run(63000,True)
