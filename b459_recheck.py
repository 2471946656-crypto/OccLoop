"""Audit images, motion limits, assignment references, path decisions and guarded errors."""
import json
import numpy as np
from b45_bank import render,extract
from b422_bank import fill
from b457_recheck import scores
from b459_grid import D,V,EPS,GRID,ROOT,LAWS,P,TICKS,TIMES,POLICY,file,BLOCKS


def image(row):
    raw = render(int(row['seed']),row['observed'].reshape(-1,3,3,2),np.tile(TICKS,2),
                 np.zeros((2,2)),row['hom'],row['poly'][:row['vertices']])
    np.testing.assert_array_equal(row['frames'].reshape(raw.shape),raw)
    centers,valid = extract(raw,row['hom'],3)
    z = fill(centers,raw,row['hom']).reshape(row['restored'].shape)
    assert np.isfinite(z).all()
    np.testing.assert_array_equal(z,row['restored'])
    return z


def independent_motion(row,t):
    # Complex representation independent of the renderer trajectory function.
    angle = (row['phase']+2*np.pi/3*np.arange(3)+row['direction']*row['rate']*t[...,None]
             +row['amp']*np.sin(t[...,None]*row['omega']+row['offset']))
    w = row['radius']*np.exp(1j*angle)
    return np.stack([w.real,w.imag],axis=-1)*row['axes']+row['center']


def reference(row,obs):
    real = independent_motion(row,TIMES)
    np.testing.assert_allclose(real,row['actual'],atol=1.e-13)
    span = (TIMES-row['delay'])[:,None]+row['width'][:,None]*np.array([-.5,0.,.5])
    measured = independent_motion(row,span)+row['jitter'][:,None,None]
    np.testing.assert_allclose(measured,row['observed'][0],atol=1.e-13)
    assert row['radius']*row['axes'].max()*(row['rate']+row['amp'].max()*row['omega'].max())<=V
    assert 2*row['radius']*row['axes'].min()*np.sin(np.pi/3-row['amp'].max())>=D-1.e-14
    delta = np.linalg.norm(obs[0,[0,-1],:,None]-real[[0,-1],None,:],axis=-1)
    a,b = delta.argmin(2)
    assert len(set(a))==len(set(b))==3
    return int(np.flatnonzero((P==a.argsort()[b]).all(1))[0])


def guarded(x,t,v,d,eps,first):
    # Does not call either schedule implementation or the original Hungarian matcher.
    if first:
        bound = d*(np.pi/6-np.arcsin(np.sqrt(3)*eps/d))*2/np.sqrt(3)
    else:
        bound = (d-2*eps)*np.pi/(3*np.sqrt(3))-2*eps
    if (v*(t[3:]-t[:-3])>=bound).any():
        return np.full(len(x),-1),np.zeros((len(x),3),int)-1
    votes = []
    for start in [1,2,3]:
        route = [0,*range(start,len(t)-1,3),len(t)-1]
        current = np.broadcast_to(np.arange(3),(len(x),3))
        valid = np.ones(len(x),bool)
        for i in route:
            sep = np.linalg.norm(x[:,i]-np.roll(x[:,i],1,axis=1),axis=-1)
            valid &= sep.min(1)>=d-2*eps-1.e-10
        for i,j in zip(route,route[1:]):
            r = np.linalg.norm(x[:,i,None]-x[:,j,P],axis=3)
            choose = (r*r).sum(2).argmin(1)
            valid &= r[np.arange(len(x)),choose].max(1)<=v*(t[j]-t[i])+2*eps+1.e-10
            current = np.take_along_axis(P[choose],current,axis=1)
        labels = current.argsort(1)
        q = (labels[:,None]==P).all(2).argmax(1)
        votes.append(np.where(valid,q,-1))
    votes = np.column_stack(votes)
    count = (votes[:,:,None]==np.arange(6)).sum(1)
    return np.where(count.max(1)>=2,count.argmax(1),-1),votes


def run(law):
    with np.load(ROOT/(law+'.npz')) as f:
        result = {k:f[k] for k in f.files}
    state = dict(images=0,enumerated=0,conditional=0,wrong_by_site=[0]*4,
                 wrong_carriers=0,wrong_with_3_votes=0,wrong_despite_limits=0)
    flagged = []
    for j in range(BLOCKS):
        with np.load(file(law,j)) as f:
            bank = {k:f[k] for k in f.files}
        obs = []
        ids = slice(j*20,j*20+20)
        for k in range(20):
            row = {key:y[k] for key,y in bank.items()}
            z = image(row)
            assert row['truth']==reference(row,z)
            obs.append(z)
            state['images'] += len(z)*z.shape[1]
        obs = np.stack(obs)
        for method,ticks in POLICY.items():
            t = GRID[ticks]
            ix = [TICKS.tolist().index(tick) for tick in ticks]
            variants = []
            for faulty in range(len(ix)-1):
                chosen = [obs[:,int(q==faulty and faulty>0),k] for q,k in enumerate(ix)]
                variants.append(np.stack(chosen,axis=1))
            sets = np.stack(variants,axis=1)
            x = sets.reshape(-1,len(t),3,2)
            pred = result[method+'_pred'][ids].reshape(len(x),-1)
            if method!='old':
                brute = np.concatenate([scores(x[r:r+12],t) for r in range(0,len(x),12)])
                np.testing.assert_array_equal(pred[:,:5],brute)
                state['enumerated'] += brute.size
            guard,votes = guarded(x,t,V,D,EPS,method!='old')
            np.testing.assert_array_equal(guard,pred[:,-1])
            state['conditional'] += len(x)
            y = bank['truth']
            wrong = ((guard>=0)&(guard!=np.repeat(y,len(t)-1))).reshape(len(obs),-1)
            state['wrong_despite_limits'] += int((result[method+'_premise'][ids]&wrong).sum())
            if method=='new':
                released = wrong & bank['keep'][:,None]
                state['wrong_carriers'] += int(released.any(1).sum())
                state['wrong_by_site'] = (np.array(state['wrong_by_site'])+released.sum(0)).tolist()
                same = (votes==guard[:,None]).all(1).reshape(released.shape)
                state['wrong_with_3_votes'] += int((same&released).sum())
                for a,b in zip(*np.where(released)):
                    flagged.append(dict(seed=int(bank['seed'][a]),slot=int(b),delay=float(bank['delay'][a,1]),
                                        votes=votes[a*4+b].tolist(),winner=int(guard[a*4+b]),truth=int(y[a])))
    state['wrong_cases'] = flagged
    return state


if __name__=='__main__':
    rows = {}
    for name in LAWS:
        rows[name] = run(name)
        print(name,{k:v for k,v in rows[name].items() if k!='wrong_cases'},flush=True)
    (ROOT/'recheck.json').write_text(json.dumps(rows,indent=1)+'\n',encoding='utf8')
