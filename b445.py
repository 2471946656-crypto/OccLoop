"""Sealed comparison and paired order intervention. Each stored row remains indexed by source job."""
import csv
import json
import numpy as np
import torch

from b44 import interval,calibration
from b443 import holm
from b444_policy import Trial as Previous
from b444_physics import measured
from b445_policy import (StreamPolicies,MAIN,MECHANISMS,ADAPTIVE,STATIC,FIXED,HISTORY,OLD,
                         VERIFY,METHODS)
from b445_model import RUNS
from b445_bank import OUT, ALL, SUITES, TEST, file, scenario
from b44_evidence import singles

CACHE = OUT.parent.parent/'runs/b445'
ANCHOR = 'prior_pool'
SCHEDULE = dict(stable=0,switch16=16,switch1=1)
LABELS = ('seed','common','truth','ok')


def derive(previous,pathname):
    with np.load(pathname) as f:
        x = singles(f['restored'])
        scores,meta = previous(x)
        row = measured(x)
        np.testing.assert_array_equal(row['ok'],meta['ok'])
        out = {k:scores[k].reshape(-1,4) for k in OLD}
        out['b444'] = scores['gate'].reshape(-1,4)
        out.update(ok=row['ok'].reshape(-1,4),logit=row['logit'].reshape(-1,4,6,16))
        # Not part of the state. Saved solely for the final scorer.
        out.update(seed=f['seed'],common=f['common'],truth=f['truth'])
    return out


def measure_all():
    torch.set_num_threads(2)
    prev = Previous()
    rows = []
    for j in ALL:
        rows.append(derive(prev,file(j)))
        if j%16==15:
            print('measured',j+1,flush=True)
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def run(row,policies,period):
    ids = TEST if period else ALL
    predictions = policies.apply(row['logit'][ids],row['ok'][ids],period)
    np.testing.assert_array_equal(predictions.pop('reference_check'),row[ANCHOR][ids])
    static = {k:val[ids] for k,val in row.items() if k!='logit'}
    assert not set(static)&set(predictions)
    return {**static,**predictions}


def unit(values,changed):
    # Matched reorders couple four original flows. Retain all four as a cluster.
    return values.reshape(4,32).sum(0) if changed else values


def paired(b,key,groups,changed=False,subset=()):
    keep = b['common']
    y = b['truth'][:,:,None]
    ok = keep[:,:,None]&b['ok']
    use = subset or (*MAIN,*RUNS,'empty_history')
    scores,deltas = {},{}
    final = b[key]
    bad = final!=y
    for k in use:
        e = b[k]!=y
        diff = (e.astype(int)-bad)*keep[:,:,None]
        a = unit(diff.sum((1,2)),changed)
        first = unit(diff[:,:,0].sum(1),changed)
        pers = unit(((e.all(2).astype(int)-bad.all(2))*keep).sum(1),changed)
        deltas[k] = a
        same = e.all(2)&(b[k]==b[k][:,:,:1]).all(2)&(b[k][:,:,0]>=0)
        scores[k] = dict(errors=int(e[keep].sum()),first=int(e[keep,0].sum()),
                         persistent=int(e[keep].all(1).sum()),same=int(same[keep].sum()),
                         missing=int((b[k][keep]<0).sum()),all_errors=int(e.sum()),
                         rescue=int((diff>0).sum()),harm=int((diff<0).sum()),
                         wrong_to_wrong=int((bad&e&(b[k]!=final)&ok).sum()),
                         saved=interval(a,groups),saved_first=interval(first,groups),
                         saved_persistent=interval(pers,groups))
    return scores,deltas


def summarize(b,groups,changed=False):
    scores,d = paired(b,'memory',groups,changed)
    primary = holm({k:d[k] for k in MAIN})
    mechanism = holm({k:d[k] for k in MECHANISMS})
    verification,delta = paired(b,ANCHOR,groups,changed,VERIFY)
    check = holm(delta)
    def passed(keys,pvals):
        return all(scores[k]['saved'][1]>0 and scores[k]['saved_persistent'][0]>=0 and
                   pvals[k]['holm']<.05 for k in keys)
    keep = b['common']
    valid = keep[:,:,None]&b['ok']
    correct = b['truth'][:,:,None]
    wrong = b['memory']!=correct
    switched = (b['memory']!=b[ANCHOR])&valid
    assert not (switched&b['unanimous']).any()
    p = b['prob'].max(3)
    return dict(scenes=int(keep.sum()),trials=int(4*keep.sum()),valid=int(valid.sum()),
                metrics=scores,primary=primary,mechanisms=mechanism,
                physical_replication=dict(metrics=verification,tests=check),
                switches=int(switched.sum()),unanimous=int((valid&b['unanimous']).sum()),
                risk=calibration(wrong[valid],1-p[valid]),
                risk_initial=calibration((b[ANCHOR]!=correct)[valid],1-b['physical_score'][valid]),
                high_persistent=int((wrong.all(2)&((p>.99)&valid).all(2)).sum()),
                passes=dict(static=passed(STATIC,primary),online=passed(ADAPTIVE,primary),
                            previous=passed((*HISTORY,'b444'),primary),all_adjusted=passed(MAIN,primary),
                            history=passed(('memoryless','empty_history'),mechanism)))


def effects(b,old):
    keep = b['common']
    y = b['truth'][:,:,None]
    contrast = {}
    for k in (*METHODS,ANCHOR,'b444'):
        e = b[k]!=y
        base = old[k][TEST]!=y
        diff = ((e.astype(int)-base)*keep[:,:,None]).sum((1,2))
        pers = ((e.all(2).astype(int)-base.all(2))*keep).sum(1)
        contrast[k] = dict(extra_errors=interval(unit(diff,True),1),
                           extra_persistent=interval(unit(pers,True),1),
                           altered=int(((b[k]!=old[k][TEST])&keep[:,:,None]).sum()))
    for k in (ANCHOR,'b444','memoryless','empty_history'):
        assert contrast[k]['altered']==0
    return contrast


def write_tabs(b,key):
    with (OUT/(key+'_streams.csv')).open('w',newline='') as f:
        w = csv.writer(f)
        names = (*MAIN,*RUNS,'empty_history')
        w.writerow(['source_flow','source_family','released',*names])
        for j,keep in enumerate(b['common']):
            w.writerow([j,scenario(j),int(keep.sum()),*[int((b[k][j,keep]!=b['truth'][j,keep,None]).sum())
                                                         for k in names]])
    with (OUT/(key+'_jobs.csv')).open('w',newline='') as f:
        w = csv.writer(f)
        names = ('dp','fitted','b444',ANCHOR,'forget_2','memoryless','empty_history',
                 'memory','again','third','unlimited','no_dp')
        w.writerow(['source_flow','source_family','source_row','seed','common','truth','draw','valid',
                    *names,'confidence','gain'])
        for j,i,k in np.ndindex(b['memory'].shape):
            w.writerow([j,scenario(j),i,b['seed'][j,i],int(b['common'][j,i]),b['truth'][j,i],k,
                        int(b['ok'][j,i,k]),*[b[name][j,i,k] for name in names],
                        b['prob'][j,i,k].max(),b['gain'][j,i,k]])


def report(b):
    summary = dict(primary=MAIN,adaptive=ADAPTIVE,mechanisms=MECHANISMS,replication=VERIFY)
    for tag,ids,families in SUITES:
        summary[tag] = summarize({k:v[ids] for k,v in b.items()},4)
        for name in families:
            subset = [j for j in ids if scenario(j)==name]
            summary[name] = summarize({k:v[subset] for k,v in b.items()},1)
    return summary


def result_line(name,r):
    m = r['metrics']
    print(name,r['passes'],min((m[k]['errors'],k) for k in STATIC),
          min((m[k]['errors'],k) for k in ADAPTIVE),{k:m[k]['errors'] for k in
          (ANCHOR,'b444','memory','memoryless','empty_history','unlimited')},flush=True)


def score(row):
    policies = StreamPolicies()
    b = run(row,policies,0)
    np.savez_compressed(OUT/'stable.npz',**b)
    write_tabs(b,'stable')
    stats = report(b)
    for tag,_,families in SUITES:
        result_line(tag,stats[tag])
    for key,period in list(SCHEDULE.items())[1:]:
        moved = run(row,policies,period)
        for k in (*LABELS,*OLD,'b444'):
            np.testing.assert_array_equal(moved[k],b[k][TEST],err_msg=k)
        np.savez_compressed(OUT/(key+'.npz'),**moved)
        write_tabs(moved,key)
        s = summarize(moved,1,True)
        s['vs_stable'] = effects(moved,b)
        result_line(key,s)
        stats[key] = s
    (OUT/'results.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    CACHE.mkdir(exist_ok=True,parents=True)
    cache = CACHE/'observations.npz'
    if '--from-cache' in sys.argv:
        with np.load(cache) as f:
            row = {k:f[k] for k in f.files}
    else:
        row = measure_all()
        np.savez(cache,**row)
    score(row)
