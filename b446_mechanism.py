"""Separate the current set of measurements from prior work orders; never update on labels."""
import json
import numpy as np
import torch
from b44 import interval
from b44_evidence import singles
from b444_physics import measured
from b446_features import moments,trace,rows,prepare
from b446_model import predict,restore,CFG
from b446_dev import axis_dp
from b446_intervention import OUT,IDS,LEVELS,ROOT,shard

NAMES = ('current','past','both')


def observation(c):
    x = singles(c)
    score = measured(x)
    z = np.concatenate([score['logit'],axis_dp(x)[...,None]],2)
    valid = score['ok'].reshape(80,4).T
    state = moments(x).reshape(80,4,-1).swapaxes(0,1)
    h,proposals,anchor = prepare(z,CFG['T'])
    return h,state,valid,proposals,anchor


def choose(evidence,past,model):
    x,now,valid,avail,anchor = evidence
    current = now.swapaxes(0,1).reshape(320,-1)
    feat = rows(x,current,past.swapaxes(0,1).reshape(320,-1),'axis')
    pred,_ = predict((feat,avail,anchor,x.shape[-1]),*model)
    return np.where(valid.T,pred.reshape(80,4),-1).astype('i1')


def flow(j,model):
    with np.load(shard(j),allow_pickle=False) as f:
        d = {k:f[k] for k in ['truth','common','seed','feasible']}
        c = f['restored']
    shared = d['feasible'].all(0)
    original = observation(c[0])
    prior = trace(original[1],original[2])
    for key in (*NAMES,'anisodp','offers','ok'):
        d[key] = []
    for index,level in enumerate(LEVELS):
        o = observation(c[index]) if index else original
        # Only physically matched alternatives are admitted into replacement histories.
        history_input = np.where(shared[None,:,None],o[1],original[1])
        valid = np.where(shared[None,:],o[2],original[2])
        past = trace(history_input,valid)
        d['current'].append(choose(o,prior,model))
        d['past'].append(choose(original,past,model))
        d['both'].append(choose(o,past,model))
        d['ok'].append(o[2].T)
        d['anisodp'].append(np.where(o[2].T,o[4].reshape(80,4),-1).astype('i1'))
        d['offers'].append(o[3].reshape(80,4,6))
        np.testing.assert_array_equal(d['past'][-1][0],d['past'][0][0])
    return {k:np.asarray(v) for k,v in d.items()}


def verify(d):
    idx = list(IDS)
    with np.load(OUT/'stable.npz') as ref:
        for k in ('common','seed','truth'):
            np.testing.assert_array_equal(d[k],ref[k][idx])
        for k in ('anisodp','offers','ok'):
            np.testing.assert_array_equal(d[k][:,0],ref[k][idx])
        for k in NAMES:
            np.testing.assert_array_equal(d[k][:,0],ref['axis'][idx])


def report(d):
    result = {}
    for name,idx in [('spread',slice(0,24)),('fork',slice(24,None))]:
        mask = d['common'][idx]
        feasible = d['feasible'][idx]
        keep = mask&feasible.all(1)
        out = dict(scenes=int(keep.sum()),released=int(mask.sum()),trials=int(keep.sum()*4),
                   failed=(mask[:,None]&~feasible).sum((0,2)).tolist())
        truth = d['truth'][idx][:,:,None]
        base = d['current'][idx][:,0]
        initial = (base!=truth)&keep[:,:,None]
        for index,level in enumerate(LEVELS):
            offers = d['offers'][idx][:,index]
            ok = d['ok'][idx][:,index]
            available = np.take_along_axis(offers,truth[...,None],-1)[...,0]
            cell = dict(missing=int((~ok&keep[:,:,None]).sum()),
                        missed=int((ok&keep[:,:,None]&~available).sum()))
            for k in ('anisodp',*NAMES):
                vote = d[k][idx][:,index]
                bad = (vote!=truth)&keep[:,:,None]
                old = initial if k!='anisodp' else (d[k][idx][:,0]!=truth)&keep[:,:,None]
                delta = old.astype(int)-bad
                cell[k] = dict(errors=int(bad.sum()),persistent=int(bad.all(2).sum()),
                               rescued=int((delta>0).sum()),harmed=int((delta<0).sum()),
                               saved=interval(delta.sum((1,2)),1))
            # The time-history contrast is paired at each fixed current measurement.
            both = d['both'][idx][:,index]!=truth
            cur = d['current'][idx][:,index]!=truth
            cell['additional_history_saving'] = interval(((cur.astype(int)-both)*keep[:,:,None]).sum((1,2)),1)
            out[str(level)] = cell
        result[name] = out
    return result


def main():
    torch.set_num_threads(2)
    model = restore('axis')
    runs = []
    for j in IDS:
        runs.append(flow(j,model))
        if (j+1)%8==0:
            print('checked',j+1,flush=True)
    d = {k:np.stack([a[k] for a in runs]) for k in runs[0]}
    verify(d)
    np.savez_compressed(ROOT/'policy.npz',**d)
    result = report(d)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for key,val in result.items():
        print(key,val['trials'],[(level,val[str(level)]['both']['errors']) for level in LEVELS])


if __name__=='__main__':
    main()
