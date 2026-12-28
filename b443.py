"""B44.3 full paired comparison, retaining the initial choice and the feasible alternatives."""
import csv
import json
import numpy as np
import torch

from b44 import evaluate_policy, interval, calibration
from b442 import signs
from b443_bank import SUITES, ALL, TEST, scenario, file, OUT
from b443_policy import Trial
from b443_physics import LABELS, PHYSICAL, RULES

TRAD = (*PHYSICAL,'geogrid','anisodp','vote','borda')
HISTORY = ('b432','b44','b442')
MAIN = (*TRAD,*HISTORY)
ABLATE = ('no_hold','no_dp','unbounded','uncap_fixed','naked','linear_head')


def holm(d):
    # Evaluate all whole-stream paired sign flips with the same random draws.
    # Integer signed sums of up to 27648 are exactly representable in float32.
    a = np.stack(list(d.values()),1)
    mask = signs(len(a))
    tally = np.zeros(a.shape[1],dtype=int)
    for i in range(0,len(mask),4096):
        q = mask[i:i+4096].astype('f')@a.astype('f')
        tally += (q>=a.sum(0)).sum(0)
    mc = int(len(a)>16)
    raw = dict(zip(d,((tally+mc)/(len(mask)+mc)).tolist()))
    largest = 0.
    out = {}
    for i,k in enumerate(sorted(raw,key=raw.get)):
        largest = max(largest,min(1.,raw[k]*(len(raw)-i)))
        out[k] = dict(p=raw[k],holm=largest)
    return out


def summary(b,names,groups):
    keep = b['common']
    ok = keep[:,:,None]&b['ok']
    target = b['truth'][:,:,None]
    result = b['capped']
    wrong = result!=target
    stats,d = {},{}
    for k in names:
        other = b[k]
        e = other!=target
        same = e.all(2)&(other==other[:,:,:1]).all(2)&(other[:,:,0]>=0)
        diff = (e.astype(int)-wrong)*keep[:,:,None]
        d[k] = diff.sum((1,2))
        repeat = ((e.all(2).astype(int)-wrong.all(2))*keep).sum(1)
        stats[k] = dict(errors=int(e[keep].sum()),first=int(e[keep,0].sum()),
                        persistent=int(e[keep].all(1).sum()),same=int(same[keep].sum()),
                        all_errors=int(e.sum()),missing=int((other[keep]<0).sum()),
                        saved=interval(d[k],groups),saved_persistent=interval(repeat,groups),
                        saved_first=interval(diff[:,:,0].sum(1),groups),
                        rescue=int((diff>0).sum()),harm=int((diff<0).sum()),
                        wrong_to_wrong=int(((result!=other)&wrong&e&ok).sum()))
    primary = holm({k:d[k] for k in MAIN})
    mechanisms = holm({k:d[k] for k in ABLATE})
    def passed(keys):
        return all(stats[k]['saved'][1]>0 and stats[k]['saved_persistent'][0]>=0
                   and primary[k]['holm']<.05 for k in keys)
    first = b['initial']
    switch = (result!=first)&ok
    offered = (first!=b['proposed'])&ok
    assert (switch<=offered).all()
    proposals = ((first!=target).astype(int)-(b['proposed']!=target))*ok
    expected = (proposals.sum((1,2))*switch.sum((1,2))/offered.sum((1,2)).clip(min=1)).sum()
    persistent = wrong.all(2)
    acc = b['prob'].max(3)
    policy = dict(switches=int(switch.sum()),offers=int(offered.sum()),all_net=int(proposals.sum()),
                  same_count_random=float(expected),agreements_with_dp=int((ok&b['selected_by_dp']).sum()),
                  changed_to_dp=int((switch&b['selected_by_dp']).sum()),only_dp=int((ok&b['dp_only']).sum()),
                  without_votes=int((ok&b['no_vote']).sum()),protected=int((ok&(b['margin']>4.)).sum()),
                  violations=int((switch&(b['margin']>4.)).sum()),
                  high_conf_persistent=int((persistent&((acc>.99)&ok).all(2)).sum()))
    return dict(scenes=int(keep.sum()),trials=int(keep.sum()*4),valid=int(ok.sum()),
                metrics=stats,primary=primary,mechanism=mechanisms,policy=policy,
                passes=dict(geometry=passed(TRAD),previous=passed(HISTORY),all_adjusted=passed(MAIN)),
                risk_new=calibration(wrong[ok],1-acc[ok]),
                risk_old=calibration((first!=target)[ok],1-b['initial_prob'][ok]))


def report(b,names):
    out = dict(names=names,traditional=TRAD,history=HISTORY,mechanisms=ABLATE)
    for key,ids,families in SUITES:
        out[key] = summary({k:v[ids] for k,v in b.items()},names,len(families))
        for family in families:
            idx = [j for j in ids if scenario(j)==family]
            out[family] = summary({k:v[idx] for k,v in b.items()},names,1)
    return out


def save(b,names):
    np.savez_compressed(OUT/'policy.npz',**b)
    stats = report(b,names)
    (OUT/'results.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    with (OUT/'jobs.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['run','family','seed','common','truth','draw','valid',*names,'margin','confidence','gain'])
        for j,i,k in np.ndindex(b['capped'].shape):
            w.writerow([j,scenario(j),b['seed'][j,i],int(b['common'][j,i]),b['truth'][j,i],k,
                        int(b['ok'][j,i,k]),*[b[name][j,i,k] for name in names],
                        b['margin'][j,i,k],b['prob'][j,i,k].max(),b['gain'][j,i,k]])
    with (OUT/'streams.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['run','family','released','decisions',*names])
        for j,keep in enumerate(b['common']):
            w.writerow([j,scenario(j),int(keep.sum()),int(keep.sum()*4),
                        *[int((b[name][j,keep]!=b['truth'][j,keep,None]).sum()) for name in names]])
    for key,ids,families in SUITES:
        for name in (key,*families):
            met = stats[name]['metrics']
            print(name,stats[name]['passes']['all_adjusted'],min((met[k]['errors'],k) for k in TRAD),
                  *[met[k]['errors'] for k in ('dp','b442','hard_template','initial','capped','no_hold',
                                                'no_dp','unbounded','linear_head')],flush=True)


def evaluate():
    torch.set_num_threads(2)
    trial = Trial()
    rows = []
    for j in ALL:
        row,names = evaluate_policy(trial,file(j))
        rows.append(row)
        if (j+1)%16==0:
            print('scored',j+1,flush=True)
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]},names


if __name__=='__main__':
    save(*evaluate())
