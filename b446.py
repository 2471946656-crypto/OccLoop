"""Matched scoring of frozen strategies and causal correction after the main B44.5 test."""
import csv
import json
import numpy as np
import torch
from b44 import interval
from b443 import holm
from b444_policy import Trial as Previous,TRAD as STATIC
from b445_policy import ADAPTIVE
from b445 import derive
from b44_evidence import singles
from b446_bank import OUT,ALL,TEST,SUITES,file,scenario
from b446_dev import CACHE,axis_dp
from b446_features import moments
from b446_policy import (AxisPolicies,PRIMARY,ABLATIONS,REPLICATION,EXTRA,
                         GRID,ALL_METHODS)

BASE = 'anisodp'
SCORE = 'axis'
LABELS = ('seed','truth','common','ok')


def measure(previous,path):
    row = derive(previous,path)
    with np.load(path) as f:
        c = singles(f['restored'])
    row['mom'] = moments(c).reshape(80,4,-1)
    extra = axis_dp(c).reshape(80,4,6)
    row['z'] = np.concatenate([row.pop('logit'),extra[...,None]],-1)
    assert row['z'].shape==(80,4,6,17)
    for k,beta in GRID.items():
        labels = axis_dp(c,beta).argmax(1).reshape(80,4)
        row[k] = np.where(row['ok'],labels,-1).astype('i1')
    return row


def measure_all():
    previous = Previous()
    rows = []
    for j in ALL:
        rows.append(measure(previous,file(j)))
        if j%16==15:
            print('measured',j+1,flush=True)
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def run(row,policies,switched=False):
    ix = TEST if switched else ALL
    z = policies.apply(row['z'][ix],row['mom'][ix],row['ok'][ix],switched)
    retained = {k:v[ix] for k,v in row.items() if k not in ('z','mom')}
    np.testing.assert_array_equal(z.pop('check_dp'),retained[BASE])
    np.testing.assert_array_equal(z.pop('check_ref'),retained['prior_pool'])
    assert not set(z)&set(retained)
    result = {**retained,**z}
    assert set(ALL_METHODS).issubset(result)
    return result


def cluster(d,switched):
    flow = d.reshape(len(d),-1).sum(1)
    return flow.reshape(4,-1).sum(0) if switched else flow


def difference(b,ref,main,groups,switched):
    keep = b['common']
    y = b['truth'][:,:,None]
    a = b[ref]!=y
    c = b[main]!=y
    d = (a.astype(int)-c)*keep[:,:,None]
    delta = cluster(d,switched)
    pers = (a.all(2).astype(int)-c.all(2))*keep
    matched = (b[ref]==b[ref][:,:,:1]).all(2)&(b[ref][:,:,0]>=0)
    row = dict(errors=int(a[keep].sum()),persistent=int(a[keep].all(1).sum()),
               same=int((a.all(2)&matched&keep).sum()),first=int(a[keep,0].sum()),
               all_errors=int(a.sum()),rescue=int((d>0).sum()),harm=int((d<0).sum()),
               wrong_to_wrong=int(((b[ref]!=b[main])&a&c&keep[:,:,None]&b['ok']).sum()),
               saved=interval(delta,groups),saved_first=interval(cluster(d[:,:,0],switched),groups),
               saved_persistent=interval(cluster(pers,switched),groups))
    return row,delta


def mean_sum(x,s):
    return dict(mean=float(x[s].mean()) if s.any() else None,total=float(x[s].sum()))


def mechanism(b):
    valid = b['common'][:,:,None]&b['ok']
    shape = valid.shape
    y = np.broadcast_to(b['truth'][:,:,None],shape)
    pred,anchor = b[SCORE],b[BASE]
    selected = pred.clip(min=0)
    def has(flags,k):
        return np.take_along_axis(flags,k[...,None],-1)[...,0]
    a,best = b['offers16'],b['offers']
    assert (has(best,selected)|~valid).all()
    only = valid&~has(a,selected)
    switched = valid&(pred!=anchor)
    p = b['outcomes'][(*np.indices(shape),selected)]
    return dict(n16_all_wrong=int((~has(a,y)&valid).sum()),
                n17_all_wrong=int((~has(best,y)&valid).sum()),
                unique_selected=int(only.sum()),unique_correct=int(((pred==y)&only).sum()),
                anchor_errors_recoverable=int((valid&(anchor!=y)&has(best,y)).sum()),
                unanimous=int(((best.sum(-1)==1)&valid).sum()),switched=int(switched.sum()),
                predicted_rescue=mean_sum(p[:,:,:,2],switched),predicted_harm=mean_sum(p[:,:,:,0],switched),
                axis_weight=mean_sum(b['axis_weight'],valid))


def summarize(b,groups=4,switched=False):
    values,d = {},{}
    for key in ALL_METHODS:
        values[key],d[key] = difference(b,key,SCORE,groups,switched)
    primary = holm({k:d[k] for k in PRIMARY})
    ablate = holm({k:d[k] for k in ABLATIONS})
    replication,dr = {},{}
    for candidate,ref in REPLICATION.items():
        replication[candidate],dr[candidate] = difference(b,ref,candidate,groups,switched)
    def test(keys,family=primary):
        return all(values[k]['saved'][1]>0 and values[k]['saved_persistent'][0]>=0
                   and family[k]['holm']<.05 for k in keys)
    return dict(scenes=int(b['common'].sum()),trials=int(4*b['common'].sum()),
                missing=int((~b['ok'][b['common']]).sum()),metrics=values,
                primary=primary,ablation=ablate,replication=replication,insertion_tests=holm(dr),
                mechanism=mechanism(b),
                passes=dict(all_primary=test(PRIMARY),axis_dp=test([BASE]),
                            tradition=test((*STATIC,*GRID,'physical17',*ADAPTIVE,*EXTRA)),
                            history=test(('current','zero_past'),ablate),
                            extra_dp=test(('mask_axis','no_axis'),ablate)))


def write_tabs(b,key):
    with (OUT/(key+'_streams.csv')).open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['source_flow','source_family','released',*ALL_METHODS])
        for j,m in enumerate(b['common']):
            w.writerow([j,scenario(j),int(m.sum()),*[int((b[k][j,m]!=b['truth'][j,m,None]).sum())
                                                    for k in ALL_METHODS]])
    with (OUT/(key+'_jobs.csv')).open('w',newline='') as f:
        w = csv.writer(f)
        names = ('dp','fitted',BASE,'prior_pool','physical17','b445','inserted',
                 SCORE,'again','third','mask_axis','no_axis','current','zero_past','direct')
        w.writerow(['source_flow','source_family','source_row','seed','common','truth','draw','valid',
                    *names,'candidates16','candidates17','rescue_prediction','harm_prediction'])
        for j,t,r in np.ndindex(b[SCORE].shape):
            k = b[SCORE][j,t,r]
            correction = k>=0 and k!=b[BASE][j,t,r]
            q = b['outcomes'][j,t,r,k]
            w.writerow([j,scenario(j),t,b['seed'][j,t],int(b['common'][j,t]),b['truth'][j,t],r,
                        int(b['ok'][j,t,r]),*[b[name][j,t,r] for name in names],
                        int(b['offers16'][j,t,r].sum()),int(b['offers'][j,t,r].sum()),
                        q[2] if correction else '',q[0] if correction else ''])


def content(b,moved):
    output = dict(primary=PRIMARY,ablations=ABLATIONS,replication=REPLICATION)
    for tag,ids,names in SUITES:
        output[tag] = summarize({k:v[ids] for k,v in b.items()})
        for name in names:
            subset = [j for j in ids if scenario(j)==name]
            output[name] = summarize({k:v[subset] for k,v in b.items()},1)
    switch = summarize(moved,1,True)
    effects = {}
    y = moved['truth'][:,:,None]
    mask = moved['common']
    for k in ALL_METHODS:
        d = ((moved[k]!=y).astype(int)-(b[k][TEST]!=y))*mask[:,:,None]
        effects[k] = dict(extra_errors=interval(cluster(d,True),1),
                          altered=int(((b[k][TEST]!=moved[k])&mask[:,:,None]).sum()))
    for k in [*LABELS,*STATIC,*GRID,'prior_pool','physical17','b444','current','votes_only',
              'zero_past','offers','offers16']:
        np.testing.assert_array_equal(moved[k],b[k][TEST],err_msg=k)
    switch['vs_stable'] = effects
    output['switched'] = switch
    return output


def score(row):
    policies = AxisPolicies()
    b = run(row,policies)
    moved = run(row,policies,True)
    for key,values in [('stable',b),('switched',moved)]:
        np.savez_compressed(OUT/(key+'.npz'),**values)
        write_tabs(values,key)
    stats = content(b,moved)
    (OUT/'results.json').write_text(json.dumps(stats,allow_nan=False,indent=2)+'\n')
    for key in ('new','repeat','switched'):
        s = stats[key]
        m = s['metrics']
        print(key,s['passes'],min((m[k]['errors'],k) for k in PRIMARY),flush=True)
        print({k:m[k]['errors'] for k in (SCORE,BASE,'b445','inserted','physical17','no_axis')},flush=True)


if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    CACHE.mkdir(parents=True,exist_ok=True)
    cache = CACHE/'observations.npz'
    if '--from-cache' in sys.argv:
        with np.load(cache) as f:
            row = {k:f[k] for k in f.files}
    else:
        row = measure_all()
        np.savez(cache,**row)
    score(row)
