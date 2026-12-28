"""Locked equal-list paired evaluation of B44.2. Every observation is scored before labels."""
import json
import csv
from functools import lru_cache
import numpy as np
import torch

from b44 import interval, calibration, evaluate_policy
from b44_bank import FAMILIES
from b442_policy import JointPolicy
from b442_bank import NEW, TEST, RECHECK, OUT, file, scenario

TRAD = ('dp','fitted','linear','cubic','smooth','bounded','phase','geogrid','anisodp','vote',
        'borda','newgrid','newaniso','kinetic','kinetic_hard','expanded')
PREV = ('b44','rank','rank_open','rank_top','b432')
MAIN = TRAD+PREV
MECHANISM = ('top10','joint_solo','single','shared','separate','plain','hard','without_direct_dp')
SEEDS = ('joint','joint2','joint3')


@lru_cache(maxsize=8)
def signs(n):
    if n<=16:
        return (((np.arange(2**n)[:,None]>>np.arange(n))&1)*2-1).astype('i1')
    rng = np.random.default_rng(442552)
    return rng.integers(2,size=(99999,n),dtype=np.int8)*2-1


def holm(deltas):
    # Null: paired whole-stream outcomes are exchangeable within each stream.
    raw = {}
    for key,d in deltas.items():
        sign = signs(len(d))
        larger = int(((sign@d)>=d.sum()).sum())
        mc = int(len(d)>16)
        raw[key] = (larger+mc)/(len(sign)+mc)
    largest = 0.
    out = {}
    for i,k in enumerate(sorted(raw,key=raw.get)):
        largest = max(largest,min(1.,raw[k]*(len(raw)-i)))
        out[k] = dict(p=raw[k],holm=largest)
    return out


def summary(b,names,groups):
    keep = b['common']
    valid = keep[:,:,None]&b['ok']
    truth = b['truth'][:,:,None]
    final = b['joint']
    err = final!=truth
    metrics,deltas = {},{}
    for k in names:
        pred = b[k]
        e = pred!=truth
        diff = (e.astype(int)-err)*keep[:,:,None]
        persistent = (e.all(2).astype(int)-err.all(2))*keep
        same = e.all(2)&(pred==pred[:,:,:1]).all(2)&(pred[:,:,0]>=0)
        delta = diff.sum((1,2))
        deltas[k] = delta
        metrics[k] = dict(errors=int(e[keep].sum()),all_errors=int(e.sum()),
                          persistent=int(e[keep].all(1).sum()),same=int(same[keep].sum()),
                          first=int(e[keep,0].sum()),missing=int((pred[keep]<0).sum()),
                          saved=interval(delta,groups),
                          saved_first=interval(diff[:,:,0].sum(1),groups),
                          saved_persistent=interval(persistent.sum(1),groups),
                          rescue=int((diff>0).sum()),harm=int((diff<0).sum()),
                          wrong_to_wrong=int(((pred!=final)&e&err&valid).sum()),
                          kept_flows=int((delta==0).sum()),better_flows=int((delta>0).sum()))
    primary = holm({k:deltas[k] for k in MAIN})
    mechanism = holm({k:deltas[k] for k in MECHANISM})
    def passed(keys,adjust=False):
        return all(metrics[k]['saved'][1]>0 and metrics[k]['saved_persistent'][0]>=0
                   and (not adjust or primary[k]['holm']<.05) for k in keys)
    # All ten previous top choices can be wrong even when valid measurements exist.
    allow = b['allow10']
    mask = np.broadcast_to(truth,allow.shape[:-1])
    wrong = ~np.take_along_axis(allow,mask[...,None],axis=3)[...,0]&valid
    outside = ~np.take_along_axis(allow,final.clip(min=0)[...,None],axis=3)[...,0]&valid
    rescued = int((wrong&~err).sum())
    # Counterfactual with identical number of switches among the SAME proposal set.
    # Proposal set includes the strongest different alternative even for non-switches.
    old = b['b44']
    prob = b['prob']
    other = np.where(np.eye(6,dtype=bool)[old],-1,prob).argmax(3)
    change = (old!=final)&valid
    assert (other[change]==final[change]).all()
    possible = ((old!=truth).astype(int)-(other!=truth))*valid
    nvalid = valid.sum((1,2))
    expected = (change.sum((1,2))*possible.sum((1,2))/nvalid.clip(min=1)).sum()
    pick = dict(changes=int(change.sum()),available_alternatives=int(valid.sum()),
                proposal_net=int(possible.sum()),same_count_random_expected=float(expected),
                covered_wrong=int(wrong.sum()),fixed_outside=rescued,used_outside=int(outside.sum()),
                still_wrong_outside=int((outside&err).sum()),
                harmed_outside=int((outside&err&(old==truth)).sum()),
                saved_against_masked=metrics['top10']['saved'],
                saved_against_incumbent=metrics['b44']['saved'])
    return dict(scenes=int(keep.sum()),trials=int(4*keep.sum()),valid=int(valid.sum()),
                metrics=metrics,primary=primary,mechanism=mechanism,
                passes=dict(geometry=passed(TRAD),previous=passed(PREV),all_adjusted=passed(MAIN,True)),
                correction=pick,
                risk_new=calibration(err[valid],1-prob.max(3)[valid]),
                risk_old=calibration((old!=truth)[valid],1-b['confidence'][valid]))


def score(b,names):
    out = dict(names=names,traditional=TRAD,previous=PREV,mechanisms=MECHANISM)
    for label,blocks,families in [('unseen',TEST,NEW),('repeat',RECHECK,FAMILIES)]:
        out[label] = summary({k:v[blocks] for k,v in b.items()},names,len(families))
        for key in families:
            idx = [j for j in blocks if scenario(j)==key]
            out[key] = summary({k:v[idx] for k,v in b.items()},names,1)
    return out


def save(b,names):
    np.savez_compressed(OUT/'policy.npz',**b)
    measures = score(b,names)
    (OUT/'results.json').write_text(json.dumps(measures,indent=2,allow_nan=False)+'\n')
    with (OUT/'jobs.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['run','family','seed','common','truth','draw','valid',*names,'confidence','gain'])
        for j,i,k in np.ndindex(b['joint'].shape):
            w.writerow([j,scenario(j),b['seed'][j,i],int(b['common'][j,i]),b['truth'][j,i],k,
                        int(b['ok'][j,i,k]),*[b[name][j,i,k] for name in names],
                        b['prob'][j,i,k].max(),b['gain'][j,i,k]])
    with (OUT/'streams.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['run','family','released','decisions',*names])
        for j,keep in enumerate(b['common']):
            w.writerow([j,scenario(j),int(keep.sum()),int(keep.sum()*4),
                        *[int((b[name][j,keep]!=b['truth'][j,keep,None]).sum()) for name in names]])
    for k in ('unseen',*NEW,'repeat',*FAMILIES):
        result = measures[k]
        print(k,result['passes'],{i:result['metrics'][i]['errors']
              for i in ['b44','rank_open','dp','kinetic','joint','joint2','joint3','shared','single']})


def evaluate():
    torch.set_num_threads(2)
    policy = JointPolicy()
    rows = []
    for j in [*TEST,*RECHECK]:
        row,names = evaluate_policy(policy,file(j))
        rows.append(row)
        if (j+1)%8==0:
            print('scored',j+1,flush=True)
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]},names


if __name__=='__main__':
    save(*evaluate())
