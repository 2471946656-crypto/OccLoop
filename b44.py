"""Paired, equal-list testing. The labels are accessed after the policy calls."""
import csv
import json
from functools import lru_cache
import numpy as np
import torch
from b44_bank import ROOT, TEST, FAMILIES
from b44_evidence import singles, source
from b44_policy import Policy

PRIMARY = ('dp','fitted','phase','linear','cubic','smooth','bounded','geogrid','vote','b432')
EXTRA = ('anisodp','borda','tuned')
B = 10000


@lru_cache(maxsize=32)
def bootstrap(n,groups):
    assert n%groups==0
    rng = np.random.default_rng(440001)
    size = n//groups
    return np.column_stack([rng.integers(0,size,(B,size))+i*size for i in range(groups)])


def interval(delta,groups):
    total = delta[bootstrap(len(delta),groups)].sum(1)
    return [int(delta.sum()),*np.percentile(total,[1.25,98.75]).tolist()]


def auc(y,score):
    if y.all() or not y.any():
        return None
    lo = np.sort(score[~y])
    hi = score[y]
    return float(np.mean(lo.searchsorted(hi)+lo.searchsorted(hi,side='right'))/(2*len(lo)))


def calibration(y,p):
    if not len(y):
        return None
    bins = []
    for l,r in zip([0,.01,.05,.10,.25,.5,.75],[.01,.05,.10,.25,.5,.75,1.01]):
        take = (p>=l)&(p<r)
        bins.append([l,int(take.sum()),float(p[take].sum()),int(y[take].sum())])
    return dict(n=int(len(y)),events=int(y.sum()),expected=float(p.sum()),auc=auc(y,p),
                brier=float(np.mean((p-y)**2)),bins=bins)


def evaluate_policy(policy,path):
    with np.load(path) as data:
        pred,aux = policy(singles(data['restored']))
        row = {k:v.reshape(-1,4,*v.shape[1:]) for k,v in {**pred,**aux}.items()}
        row.update(seed=data['seed'],truth=data['truth'],common=data['common'])
    return row,list(pred)


def evaluate_files(paths):
    torch.set_num_threads(2)
    policy = Policy()
    rows = []
    for path in paths:
        row,names = evaluate_policy(policy,path)
        rows.append(row)
        if len(rows)%10==0:
            print('scored',len(rows),flush=True)
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]},names


def counts(err,keep):
    return (err*keep[:,:,None]).sum((1,2))


def report(b,names,groups=1):
    keep = b['common']
    valid = keep[:,:,None]&b['ok']
    initial = b['b432']
    final = b['b44']
    truth = b['truth'][:,:,None]
    old = initial!=truth
    new = final!=truth
    details = {}
    for k in names:
        e = b[k]!=truth
        diff = (e.astype(int)-new)*keep[:,:,None]
        recur = (e.all(2).astype(int)-new.all(2))*keep
        same = (b[k]==b[k][:,:,:1]).all(2)&e.all(2)&(b[k][:,:,0]>=0)
        details[k] = dict(errors=int(e[keep].sum()),all_errors=int(e.sum()),first=int(e[keep,0].sum()),
                          persistent=int(e[keep].all(1).sum()),same_wrong=int(same[keep].sum()),
                          missing=int((b[k][keep]<0).sum()),rescued=int((diff>0).sum()),
                          harmed=int((diff<0).sum()),better_scenes=int((diff.sum(2)>0).sum()),
                          worse_scenes=int((diff.sum(2)<0).sum()),
                          saved=interval(diff.sum((1,2)),groups),
                          saved_first=interval(diff[:,:,0].sum(1),groups),
                          saved_persistent=interval(recur.sum(1),groups))
    missing = {}
    for n in (8,10):
        mask = b['allow'+str(n)]
        supports = np.take_along_axis(mask,np.broadcast_to(truth,mask.shape[:-1])[...,None],3)[...,0]
        missing[n] = (~supports|~b['ok'])&keep[:,:,None]
    activated = (initial!=final)&valid
    disagreed = (initial!=b['direct'])&valid
    direct_gain = (old.astype(int)-(b['direct']!=truth))*valid
    k = activated.sum((1,2))
    opportunities = disagreed.sum((1,2))
    random_mean = k*direct_gain.sum((1,2))/opportunities.clip(min=1)
    gain = (old.astype(int)-new)*valid
    dp_only = (~np.take_along_axis(b['allow8'],final.clip(min=0)[...,None],3)[...,0])&activated
    audit = dict(opportunities=int(opportunities.sum()),changed=int(activated.sum()),
                 rescued=int((gain>0).sum()),harmed=int((gain<0).sum()),
                 wrong_to_wrong=int((old&new&activated).sum()),
                 expected_net=float(b['expected_gain'][activated].sum()),actual_net=int(gain.sum()),
                 random_matched_net=float(random_mean.sum()),
                 direct_recoverable=int((direct_gain>0).sum()),
                 old_oracle_errors=int(missing[8].sum()),new_oracle_errors=int(missing[10].sum()),
                 all_ten_wrong_every_time=int(missing[10].all(2).sum()),
                 correct_available_every_time=int((keep&new.all(2)&~missing[10].any(2)).sum()),
                 changed_to_dp_only=int(dp_only.sum()),dp_only_help=int((gain[dp_only]>0).sum()),
                 dp_only_harm=int((gain[dp_only]<0).sum()),
                 persistent_cleared=int((keep&old.all(2)&~new.all(2)).sum()),
                 persistent_created=int((keep&~old.all(2)&new.all(2)).sum()))
    risk = 1-b['confidence']
    first = valid[:,:,0]
    risk_report = dict(current=calibration(new[valid],risk[valid]),
                       initial=calibration(old[valid],1-b['initial_confidence'][valid]),
                       recurrent_ranking_auc=auc(new[:,:,1:].all(2)[first],risk[:,:,0][first]))
    passed = {k:r['saved'][1]>0 and r['saved_persistent'][0]>=0 for k,r in details.items()}
    return dict(released=int(keep.sum()),trials=int(keep.sum()*4),results=details,
                passed=all(passed[k] for k in PRIMARY),extra_passed=all(passed[k] for k in EXTRA),
                risk=risk_report,correction=audit,
                mechanisms={k:details[k]['saved'][1]>0 for k in ('eight','masked','method','flat','direct')})


def save(bank,names,directory,ids,families,per):
    np.savez_compressed(directory/'policy.npz',**bank)
    result = {'methods':names,'all':report(bank,names,len(families))}
    for i,k in enumerate(families):
        result[k] = report({n:v[i*per:(i+1)*per] for n,v in bank.items()},names)
    with (directory/'jobs.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('family run seed common repeat truth initial proposed final expected_gain confidence support8 support10'.split())
        for i,j in enumerate(ids):
            for m,s in enumerate(bank['seed'][i]):
                y = bank['truth'][i,m]
                for r in range(4):
                    u = (i,m,r)
                    out.writerow([families[i//per],j,s,int(bank['common'][i,m]),r,y,
                                  *[bank[k][u] for k in ('b432','direct','b44','expected_gain','confidence')],
                                  *[int(bank[k][u][y]) for k in ('allow8','allow10')]])
    (directory/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for key in ['all',*families]:
        row = result[key]
        print(key,row['passed'],[(k,row['results'][k]['errors']) for k in
              ('b44','b432','fitted','geogrid','eight','direct','method','masked','flat')],flush=True)


if __name__=='__main__':
    bank,names = evaluate_files([source('b44',j) for j in TEST])
    save(bank,names,ROOT,TEST,FAMILIES,20)
