"""Causal exact-quota evaluation. Decisions are final when a unit arrives."""
import csv
import json
import numpy as np
import torch
from b21_model import SEEDS,ROOT,load,observed,trained,forward
from b21_tune import heuristic
from b212 import get,within,predict
from b21_eval import auc,order

B = 30
METHODS = ('blend','direction','expert','fixed','enhanced','rule','margin')
TESTS = (237000,238000,239000)


def glare(prefix):
    return (prefix>.94).float().flatten(1).mean(1)


@torch.no_grad()
def batch(x,level):
    # Independently replay each policy; the blended action is chosen before acquisition.
    cfg = json.loads((ROOT/'tuning.json').read_text())
    base = json.loads((ROOT/'config.json').read_text())
    rows = predict(x,cfg)
    prefix = x[:,:3]
    high = glare(prefix)>=level
    ctx = within(prefix)
    mem = trained(20)
    for i in SEEDS:
        k = str(i)
        model = get(i)
        act = torch.where(high,model.choose(prefix),heuristic(prefix,base[k]['expert']['action']))
        z = forward(mem,observed(x,act))[0]
        c,ident = model.assess(z,ctx)
        rows['blend'+k] = (act,z,c,ident,None)
    return {k:v for k,v in rows.items() if k.rstrip('0123456789') in METHODS}


def quota(c,anchors):
    # Eight quantiles from development, plus earlier unlabeled scores within this block.
    accept = np.zeros(len(c),bool)
    forced = np.zeros(len(c),bool)
    for j,score in enumerate(c):
        t = j%B
        slots = B//2-int(accept[j-t:j].sum())
        if slots==B-t:
            accept[j] = forced[j] = True
        elif slots>0:
            prev = np.concatenate([anchors,c[j-t:j]])
            cut = np.quantile(prev,1-slots/(B-t))
            accept[j] = score>cut
    return accept,forced


def calibrate():
    x,_,_ = load(231000)
    level = float(glare(x[:,:3]).quantile(.7))
    data = batch(x,level)
    anchors = {k:np.quantile(v[2].numpy(),(np.arange(8)+.5)/8).tolist() for k,v in data.items()}
    (ROOT/'quota.json').write_text(json.dumps(dict(level=level,anchors=anchors),indent=2)+'\n')


def run(s):
    cfg = json.loads((ROOT/'quota.json').read_text())
    x,y,t = load(s)
    rows = batch(x,cfg['level'])
    y,t = y.numpy(),t.numpy()
    n = len(y)
    stats,blocks = {},{}
    with (ROOT/f'quota{s}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','method','twin','action','truth','guess','confidence','distinct',
                    'release','forced','offline','scores'])
        for k,(a,z,c,ident,_) in rows.items():
            a,z,c,ident = [v.numpy() for v in (a,z,c,ident)]
            guess = z.argmax(1)
            bad = guess!=y
            release,forced = quota(c,cfg['anchors'][k])
            offline = order(c).argsort()<n//2
            blocks[k] = (bad&release).reshape(-1,B).sum(1)
            stats[k] = dict(wrong=int(blocks[k].sum()),offline=int(bad[offline].sum()),
                            twins=int(t[release].sum()),forced=int(forced.sum()),forced_wrong=int(bad[forced].sum()),
                            all_wrong=int(bad.sum()),auc=auc(ident,t),actions=np.bincount(a,minlength=4).tolist())
            for j in range(n):
                w.writerow([s+j,k,int(t[j]),a[j],y[j],guess[j],float(c[j]),float(ident[j]),
                            int(release[j]),int(forced[j]),int(offline[j]),z[j].tolist()])
    def keys(k):
        return [k] if k in rows else [k+str(i) for i in SEEDS]
    def avg(k):
        return np.mean([blocks[m] for m in keys(k)],0)/(B//2)
    summary = {k:{field:np.mean([stats[m][field] for m in keys(k)],axis=0).tolist()
                  for field in stats[keys(k)[0]]} for k in METHODS}
    effects = {}
    for k in METHODS[1:]:
        diff = avg(k)-avg('blend')
        draws = np.random.default_rng(21).choice(diff,(10000,len(diff))).mean(1)
        effects[k] = [float(diff.mean()),*np.percentile(draws,[1.25,98.75]).tolist()]
    data = dict(n=n,release=n//2,counts=stats,summary=summary,paired=effects)
    (ROOT/f'quota{s}.json').write_text(json.dumps(data,indent=2)+'\n')
    print(s,{k:v['wrong'] for k,v in summary.items()},flush=True)


if __name__=='__main__':
    calibrate()
    for s in TESTS:
        run(s)
