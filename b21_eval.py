"""Causal action replay. Rank coverage is offline, threshold coverage is online."""
import csv
import json
import numpy as np
import torch
from b21_model import SEEDS,ROOT,load,observed,restore,forward,trained,control,margin
from b21_tune import heuristic,confidence

RATES = (50,75,100)


@torch.no_grad()
def predict(x,cfg,extra=None):
    prefix = x[:,:3]
    c = cfg['rule']
    a = heuristic(prefix,c['action'])
    z = control(observed(x,a),*c['matcher'])
    conf = confidence(z,c['rank'])
    records = {'rule':(a,z,conf,conf,c['cut'])}
    matcher = trained(20)
    # Each method consumes one selected option, never the other three.
    cache = {}
    for seed in SEEDS:
        k = str(seed)
        model = restore(seed)
        plans = {name:heuristic(prefix,cfg[k][name]['action']) for name in ['fixed','expert']}
        plans['active'] = model.choose(prefix)
        if extra is not None:
            plans.update(extra(prefix,k))
        for name,a in plans.items():
            key = a.numpy().tobytes()
            if key not in cache:
                cache[key] = forward(matcher,observed(x,a))[0]
            z = cache[key]
            conf,ident = model.judge(z)
            records[name+k] = (a,z,conf,ident,cfg[k][name]['cut'])
            if name=='active':
                for ablation,v in [('margin',margin(z)),('distinct',ident)]:
                    records[ablation+k] = (a,z,v,ident,cfg[k][ablation]['cut'])
    return records


def order(v):
    return np.argsort(-v,kind='stable')


def auc(v,twins):
    p = v[~twins,None]-v[twins][None]
    return float(((p>0)+.5*(p==0)).mean())


def resample(records,main,controls,n):
    # Re-rank inside each paired bootstrap draw, including multiplicities.
    rng = np.random.default_rng(21)
    draws = {k:[] for k in [main,*controls]}
    for _ in range(20):
        weights = rng.multinomial(n,np.ones(n)/n,size=500).astype(np.int16)
        for k in draws:
            keys = [k] if k in records else [k+str(i) for i in SEEDS]
            parts = []
            for name in keys:
                v,miss = records[name]
                idx = order(v)
                w = weights[:,idx]
                used = np.cumsum(w,axis=1,dtype=np.int16)-w
                parts.append(np.stack([(np.clip(n*p//100-used,0,w)*miss[idx]).sum(1)/(n*p//100)
                                       for p in RATES],1))
            draws[k].append(np.mean(parts,0))
    data = {k:np.concatenate(v) for k,v in draws.items()}
    return {k:np.percentile(data[k]-data[main],[1.25,98.75],axis=0).T.tolist() for k in controls}


def report(tag,records,y,twins,main='active',controls=('rule','fixed','expert','margin'),prefix=''):
    y,twins = y.numpy(),twins.numpy()
    n = len(y)
    stats,values = {},{}
    with (ROOT/f'{prefix}{tag}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','method','twin','action','truth','guess','confidence','distinct',
                    'half','three_quarters','online','scores'])
        for name,(a,z,c,ident,cut) in records.items():
            a,z,c,ident = [r.numpy() for r in [a,z,c,ident]]
            guess = z.argmax(1)
            miss = guess!=y
            values[name] = (c,miss)
            def counts(m):
                return [int(m.sum()),int(miss[m].sum()),int(twins[m].sum())]
            rank = order(c).argsort()
            masks = [rank<(n*p//100) for p in RATES]
            online = c>cut
            stats[name] = dict(actions=np.bincount(a,minlength=4).tolist(),rates=[counts(m) for m in masks],
                               online=counts(online),auc=auc(ident,twins),distinct_only=float((~miss[~twins]).mean()))
            for i in range(n):
                w.writerow([tag+i,name,int(twins[i]),a[i],y[i],guess[i],float(c[i]),float(ident[i]),
                            int(masks[0][i]),int(masks[1][i]),int(online[i]),z[i].tolist()])
    groups = sorted(set(k.rstrip('0123456789') for k in stats))
    summary = {}
    for k in groups:
        sub = [stats[k]] if k in stats else [stats[k+str(i)] for i in SEEDS]
        summary[k] = {key:np.mean([r[key] for r in sub],axis=0).tolist() for key in sub[0]}
    ci = resample(values,main,controls,n)
    data = dict(summary=summary,counts=stats,intervals=ci)
    (ROOT/f'{prefix}{tag}.json').write_text(json.dumps(data,indent=2)+'\n')
    print(tag,{k:[round(r[1],2) for r in v['rates']] for k,v in summary.items()},flush=True)


def run(s):
    x,y,t = load(s)
    cfg = json.loads((ROOT/'config.json').read_text())
    report(s,predict(x,cfg),y,t)


if __name__=='__main__':
    for s in (232000,233000):
        run(s)
