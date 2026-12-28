"""Simulated lag information is encoded separately from decision-making."""
import json
import numpy as np
from b457_policy import dp,best
from b459_score import scenarios
from b4510_clock import observe
from b4510_grid import (ROOT,LAWS,BINS,TIMING,TICKS,GRID,BLOCKS,SCENES,
                        previous,file,V,D,EPS,P)


def signals(delay):
    # Evaluator-only clock simulator. No per-frame true timestamps supplied to the policy.
    return {k:delay+e<=.35 for k,e in [('minus',-.03),('central',0.),('plus',.03)]}


def inference(obs,policy):
    times = GRID[TIMING[policy]]
    lag = BINS[policy]
    z = scenarios(obs,np.searchsorted(TICKS,TIMING[policy]))
    size,reps = z.shape[:2]
    inputs = z.reshape(-1,len(times),3,2)
    pred = np.full(len(inputs),-1,'i1')
    for i,x in enumerate(inputs):
        value = observe(x,times,V,D,EPS,bad=1,lag=lag)
        if value['exit_to_entry'] is not None:
            pred[i] = np.flatnonzero((P==value['exit_to_entry']).all(1))[0]
    answers = dict(pred=pred.reshape(size,reps))
    if policy in ('low','high','naive'):
        midpoint = times.copy()
        midpoint[1:-1] -= np.mean(lag)
        for key,t in [('dp_nominal',times),('dp_midpoint',midpoint)]:
            values = []
            for k in range(0,len(inputs),64):
                part = inputs[k:k+64]
                energy = np.stack([dp(np.delete(part,j,axis=1),np.delete(t,j))
                                   for j in range(1,len(t)-1)])
                values.append(best(energy.min(0)))
            answers[key] = np.concatenate(values).reshape(size,reps)
    return answers


def audit(obs,real,delay,policy):
    times = GRID[TIMING[policy]]
    idx = np.searchsorted(TICKS,TIMING[policy])
    lo,hi = BINS[policy]
    z = scenarios(obs,idx)
    reference = np.repeat(real[:,None,idx],z.shape[1],axis=1)
    err = np.linalg.norm(z[:,:,:,None]-reference[:,:,:,P],axis=-1).max(4).min(3)
    ok = err<=EPS
    fits = ok[:,:,0]&ok[:,:,-1]&((~ok[:,:,1:-1]).sum(2)<=1)
    clock = (delay>=lo)&(delay<=hi)
    return dict(residual=err,spatial=fits,clock=clock,premise=clock[:,None]&fits)


def gather(obs,real,delay):
    branches = {}
    for key in BINS:
        branches[key] = {**inference(obs,key),**audit(obs,real,delay,key)}
    result = {name:branches[name] for name in ('naive','broad','range')}
    for name,low in signals(delay).items():
        row = dict(low=low)
        for key,a in branches['low'].items():
            select = low.reshape(len(low),*([1]*(a.ndim-1)))
            row[key] = np.where(select,a,branches['high'][key])
        result[name] = row
    return result


def counts(data,label,mask,refbad):
    pred = data['pred'][mask]
    premise = data['premise'][mask]
    row = dict(carriers=len(pred),events=int(pred.size),
               clock_violation=int((~data['clock'][mask]).sum()),spatial_violations=int((~data['spatial'][mask]).sum()),
               within=int(premise.sum()))
    if 'low' in data:
        row['low'] = int(data['low'][mask].sum())
    for key in ['pred','dp_nominal','dp_midpoint']:
        if key not in data:
            continue
        p = data[key][mask]
        fail = (p!=label[mask,None])|(p<0)
        row[key] = dict(wrong=int((fail&(p>=0)).sum()),abstain=int((p<0).sum()),
                         any_failure=int(fail.any(1).sum()),clean_failure=int(fail[:,0].sum()),
                         failures_at_sites=fail.sum(0).tolist(),failure_within=int((fail&premise).sum()),
                         still_vulnerable=int((fail.any(1)&refbad[mask]).sum()))
    return row


def run(law):
    packs = []
    for j in range(BLOCKS):
        with np.load(file(law,j)) as f:
            packs.append([f[k] for k in ('restored','actual','lag','truth','seed','keep')])
    x,reference,d,y,seeds,mask = [np.concatenate(q) for q in zip(*packs)]
    assert len(mask)==240 and mask.sum()==216
    rows = gather(x,reference,d)
    first = rows['naive']['pred']
    risk = ((first>=0)&(first!=y[:,None])).any(1)
    if law=='U':
        with np.load(previous/'U.npz') as f:
            np.testing.assert_array_equal(f['new_pred'][:,:,-1],first)
            np.testing.assert_array_equal(f['keep'],mask)
            np.testing.assert_array_equal(f['seed'],seeds)
    stats = dict(missing_reference=int((y<0).sum()))
    saved = dict(seed=seeds,keep=mask,label=y,lag=d,prior_wrong=risk)
    for name in SCENES:
        row = rows[name]
        stats[name] = dict(released=counts(row,y,mask,risk),all=counts(row,y,np.ones_like(mask),risk))
        saved.update({name+'_'+k:a for k,a in row.items()})
        print(law,name,stats[name]['released']['pred'],flush=True)
    np.savez_compressed(ROOT/(law+'.npz'),**saved)
    return stats


if __name__=='__main__':
    report = {name:run(name) for name in LAWS}
    (ROOT/'results.json').write_text(json.dumps(report,indent=1)+'\n',encoding='utf8')
