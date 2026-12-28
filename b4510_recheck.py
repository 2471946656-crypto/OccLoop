"""Recompute timing decisions with both endpoint delays and enumerate trimmed paths."""
import json
import numpy as np

from b45_bank import render,extract
from b422_bank import fill
from b457_recheck import costs
from b459_recheck import independent_motion
from b4510_clock import messages,plan
from b4510_grid import ROOT,LAWS,BLOCKS,GRID,D,V,P,EPS,BINS,TICKS,file


def replay(row):
    raw = render(int(row['seed']),row['observed'].reshape(-1,3,3,2),np.tile(TICKS,2),
                 np.zeros((2,2)),row['hom'],row['poly'][:row['vertices']])
    np.testing.assert_array_equal(raw,row['frames'].reshape(raw.shape))
    points,ok = extract(raw,row['hom'],3)
    x = fill(points,raw,row['hom']).reshape(row['restored'].shape)
    np.testing.assert_array_equal(x,row['restored'])
    assert np.isfinite(x).all()
    true_times = GRID[TICKS].copy()
    true_times[1:-1] -= row['lag']
    a = independent_motion(row,true_times)
    np.testing.assert_allclose(row['actual'],a,atol=1.e-13)
    measured = independent_motion(row,true_times[:,None]+row['width'][:,None]*np.array([-.5,0.,.5]))
    np.testing.assert_allclose(row['observed'][0],measured+row['jitter'][:,None,None],atol=1.e-13)
    d = np.linalg.norm(x[0,[0,-1],:,None]-a[[0,-1],None],axis=3)
    start,end = d.argmin(2)
    assert len(set(start))==len(set(end))==3
    np.testing.assert_array_equal(P[row['truth']],start.argsort()[end])
    return x


def verify(x,t,bounds):
    # Real durations at both lag endpoints, with no virtual time or Hungarian routine.
    span = np.repeat(t[None],2,axis=0)
    span[:,1:-1] -= np.array(bounds)[:,None]
    maxgap = (span[:,None,:]-span[:,:,None]).max(0)
    assert (np.diagonal(maxgap,3)*V < D/np.sqrt(3)*(np.pi/3-2*np.arcsin(np.sqrt(3)*EPS/D))).all()
    hist = np.zeros((len(x),6),int)
    for c in [1,2,3]:
        ids = [0,*range(c,len(t)-1,3),len(t)-1]
        good = np.ones(len(x),bool)
        chosen = np.tile(np.arange(3),(len(x),1))
        for i in ids:
            gap = np.linalg.norm(x[:,i]-np.roll(x[:,i],1,axis=1),axis=-1)
            good &= gap.min(1)>=D-2*EPS-1.e-10
        for i,j in zip(ids,ids[1:]):
            d = np.linalg.norm(x[:,i,None]-x[:,j,P],axis=3)
            best = np.square(d).sum(2).argmin(1)
            good &= d[np.arange(len(x)),best].max(1)<=V*maxgap[i,j]+2*EPS+1.e-10
            chosen = np.take_along_axis(P[best],chosen,axis=1)
        entry = chosen.argsort(1)
        hist += (entry[:,None]==P).all(2)&good[:,None]
    return np.where(hist.max(1)>=2,hist.argmax(1),-1)


def all_trimmed(x,t):
    # Every path over the other two observed interiors for each deletion.
    return np.stack([costs(np.delete(x,k,1),np.delete(t,k))[:,1,:]
                     for k in range(1,len(t)-1)]).min(0).argmin(1)


def run(law):
    with np.load(ROOT/(law+'.npz')) as f:
        frozen = {k:f[k] for k in f.files}
    stereo = count = dp = 0
    schedules = dict(naive=[0,9,10,11,20],broad=[0,9,10,11,17,18,19,20],
                     range=[0,12,13,14,19,20],low=[0,12,13,14,20],high=[0,13,14,15,20])
    for block in range(BLOCKS):
        with np.load(file(law,block)) as f:
            bank = {k:f[k] for k in f.files}
        ids = np.arange(20)+20*block
        np.testing.assert_array_equal(bank['seed'],frozen['seed'][ids])
        np.testing.assert_array_equal(bank['keep'],frozen['keep'][ids])
        inputs = np.stack([replay({k:v[i] for k,v in bank.items()}) for i in range(20)])
        stereo += 20*inputs.shape[1]*inputs.shape[2]
        for policy,ticks in schedules.items():
            times = GRID[ticks]
            lag = BINS[policy]
            ix = [TICKS.tolist().index(k) for k in ticks]
            x = np.stack([np.stack([inputs[:,int(j==s and j>0),i] for j,i in enumerate(ix)],axis=1)
                          for s in range(len(ix)-1)],axis=1).reshape(-1,len(ix),3,2)
            guard = verify(x,times,lag).reshape(20,-1)
            if len(ix)==5:
                midpoint = times.copy()
                midpoint[1:-1] -= np.mean(lag)
                nominal = all_trimmed(x,times).reshape(20,-1)
                centered = all_trimmed(x,midpoint).reshape(20,-1)
            if policy in ('naive','broad','range'):
                rows = [(policy,np.ones(20,bool))]
            else:
                rows = []
                for name,threshold in [('minus',.38),('central',.35),('plus',.32)]:
                    low = bank['lag']<=threshold
                    np.testing.assert_array_equal(low,frozen[name+'_low'][ids])
                    rows.append((name,low if policy=='low' else ~low))
            for label,mask in rows:
                np.testing.assert_array_equal(guard[mask],frozen[label+'_pred'][ids[mask]])
                count += guard[mask].size
                if len(ix)==5:
                    np.testing.assert_array_equal(nominal[mask],frozen[label+'_dp_nominal'][ids[mask]])
                    np.testing.assert_array_equal(centered[mask],frozen[label+'_dp_midpoint'][ids[mask]])
                    dp += 2*guard[mask].size
    return dict(stereo=stereo,guarded=count,trimmed=dp)


if __name__=='__main__':
    data = {}
    for name in LAWS:
        data[name] = run(name)
        print(name,data[name],flush=True)
    (ROOT/'recheck.json').write_text(json.dumps(data,indent=1)+'\n',encoding='utf8')
    common = dict(times=GRID.tolist(),n=3,speed=V,spacing=D,error=EPS,bad=1)
    table = {name:plan(**common,lag=lag) for name,lag in BINS.items()}
    for k,(lag,e) in enumerate([((0.,.45),0.),((.3,.45),.03),((.3,.45),.03558)]):
        q = dict(common,budget=3,lag=lag,estimate_error=e)
        table[f'controller_{k}'] = messages(**q)
        if k==1:
            (ROOT/'example.json').write_text(json.dumps(q,indent=1)+'\n',encoding='utf8')
    (ROOT/'schedules.json').write_text(json.dumps(table,indent=1)+'\n',encoding='utf8')
