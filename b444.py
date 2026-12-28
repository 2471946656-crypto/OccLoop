"""Whole-flow paired comparisons under equal releases and fixed shutters."""
import csv
import json
import numpy as np
import torch
from b44 import interval,calibration,evaluate_policy
from b443 import holm
from b444_bank import OUT,ALL,SUITES,file,scenario
from b444_policy import Trial,TRAD,FIXED,HISTORY,MAIN,ABLATE,NAMES,PAIR,DP


def compare(b,names,groups):
    keep = b['common']
    valid = keep[:,:,None]&b['ok']
    y = b['truth'][:,:,None]
    final = b['gate']
    initial = b['initial']
    err = final!=y
    stats,delta = {},{}
    for k in names:
        a = b[k]
        e = a!=y
        d = (e.astype(int)-err)*keep[:,:,None]
        delta[k] = d.sum((1,2))
        repeat = ((e.all(2).astype(int)-err.all(2))*keep).sum(1)
        same = e.all(2)&(a==a[:,:,:1]).all(2)&(a[:,:,0]>=0)
        stats[k] = dict(errors=int(e[keep].sum()),persistent=int(e[keep].all(1).sum()),
                        first=int(e[keep,0].sum()),same=int(same[keep].sum()),
                        all_errors=int(e.sum()),missing=int((a[keep]<0).sum()),
                        saved=interval(delta[k],groups),saved_first=interval(d[:,:,0].sum(1),groups),
                        saved_persistent=interval(repeat,groups),rescue=int((d>0).sum()),
                        harm=int((d<0).sum()),wrong_to_wrong=int(((a!=final)&e&err&valid).sum()))
    primary = holm({k:delta[k] for k in MAIN})
    mechanisms = holm({k:delta[k] for k in ABLATE})
    switch = valid&(initial!=final)
    offered = valid&~b['unanimous']
    assert (switch<=offered).all()
    alt = ((initial!=y).astype(int)-(b['proposal']!=y))*valid
    expected = (alt.sum((1,2))*switch.sum((1,2))/offered.sum((1,2)).clip(min=1)).sum()
    def passed(benchmarks):
        return all(stats[k]['saved'][1]>0 and stats[k]['saved_persistent'][0]>=0
                   and primary[k]['holm']<.05 for k in benchmarks)
    prob = b['prob'].max(3)
    mean = b['gate_weight'][valid].mean(0).tolist()
    why = dict(switched=int(switch.sum()),offered=int(offered.sum()),uniform_net=int(alt.sum()),
               same_count_random=float(expected),unanimous=int((b['unanimous']&valid).sum()),
               unsupported=int((b['no_vote']&valid).sum()),
               unanimous_errors=int((valid&b['unanimous']&err).sum()),
               high_conf_persistent=int((err.all(2)&((prob>.99)&valid).all(2)).sum()),
               mean_weight=dict(zip(NAMES,mean)))
    return dict(scenes=int(keep.sum()),trials=int(keep.sum()*4),valid=int(valid.sum()),
                metrics=stats,primary=primary,mechanisms=mechanisms,actions=why,
                passes=dict(geometry=passed(TRAD),static=passed(FIXED),
                            previous=passed(HISTORY),all_adjusted=passed(MAIN)),
                risk_new=calibration(err[valid],1-prob[valid]),
                risk_old=calibration((initial!=y)[valid],1-b['initial_prob'][valid]))


def report(b,names):
    out = dict(names=names,traditional=TRAD,fixed=FIXED,history=HISTORY,ablations=ABLATE)
    for key,ids,families in SUITES:
        out[key] = compare({k:v[ids] for k,v in b.items()},names,4)
        for family in families:
            take = [j for j in ids if scenario(j)==family]
            out[family] = compare({k:v[take] for k,v in b.items()},names,1)
    return out


def save(b,names):
    np.savez_compressed(OUT/'policy.npz',**b)
    stats = report(b,names)
    (OUT/'results.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    with (OUT/'jobs.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['run','family','seed','common','truth','draw','valid',*names,'confidence','gain'])
        for j,i,k in np.ndindex(b['gate'].shape):
            w.writerow([j,scenario(j),b['seed'][j,i],int(b['common'][j,i]),b['truth'][j,i],k,
                        int(b['ok'][j,i,k]),*[b[name][j,i,k] for name in names],
                        b['prob'][j,i,k].max(),b['gain'][j,i,k]])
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
                  *[met[k]['errors'] for k in ('dp','b443','initial','fixed','static_best','gate',
                                                'seed2','seed3','no_lane','no_dp')],flush=True)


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
