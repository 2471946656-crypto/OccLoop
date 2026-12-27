"""Independent-scene B26 evaluation and fixed-prefix memory carry diagnostic."""
import csv
import json
import numpy as np
import torch
from b23_eval import auc
from b25_eval import plans as baseline,decide as prior_decide,DEV,data,anchors,quota,B
from b26_model import restore,load,SEEDS,prefix
from b26_bank import ROOT,TEST,R,N

METHODS = ('rule','rank','mean','full','switch','correct','both')
FIELDS = ('wrong','persistent','disagreement','released_wrong','same_wrong','released_persistent',
          'changed','fixed','broken','high_wrong','high_fixed','high_broken','high_total')


def plans(d,s=None):
    for k,a,net in baseline(d):
        method = k.rstrip('0123456789')
        if method in ('rule','rank','mean','full'):
            yield k,a,net
        if method=='mean':
            seed = int(k[-2:])
            model = restore(seed)
            b,rate,pair = model.intervene(prefix(d),a)
            if s:
                np.savez_compressed(ROOT/f'prediction{s}_{seed}.npz',rate=rate.numpy(),pair=pair.numpy(),
                                    original=a.numpy(),chosen=b.numpy())
            yield f'switch{seed}',b,None
            yield f'correct{seed}',a,model
            yield f'both{seed}',b,model


def decide(d,k,a,net):
    new = d['out'][torch.arange(len(a)),0,a] if k!='rule' else d['rule']
    if k.startswith(('both','correct')):
        z = net.correct(d['pre'][:,0],new)
        return new.argmax(1).numpy(),z.argmax(1).numpy(),new.amax(1).numpy(),z.amax(1).numpy()
    raw,g,_,c = prior_decide(d,k,a,net)
    return raw,g,new.amax(1).numpy(),c


def average(values):
    return {k:float(np.mean([v[k] for v in values])) for k in values[0]}


def diagnostics(s,ds):
    y = ds[0]['y'].numpy()
    n = np.sum([v['out'][:,0].argmax(2).numpy()==y[:,None] for v in ds],0)
    i = np.arange(N)
    rows = []
    for seed in SEEDS:
        with np.load(ROOT/f'prediction{s}_{seed}.npz') as f:
            a,b = f['original'],f['chosen']
            risk = f['rate'][i,a,0]
            rescue = f['pair'][i,a]
        old,new = n[i,a],n[i,b]
        fail = old==0
        can = fail & (n.max(1)>=3)
        with np.load(ROOT/'prior.npz') as prior:
            base = prior['fail'].item()
        rows.append(dict(failure_auc=auc(risk,fail),brier=np.mean((risk-fail)**2),
                         prior_brier=np.mean((base-fail)**2),predicted=risk.mean(),actual=fail.mean(),
                         switches=(a!=b).sum(),opportunities=can.sum(),rescued=(fail&(new>=3)).sum(),
                         harmed=((old>=3)&(new==0)).sum(),any_repair=(fail&(new>0)).sum(),
                         new_failure=((old>0)&(new==0)).sum(),
                         rescue_auc=auc(rescue[fail].flatten(),(n[fail]>=3).flatten())))
    return average(rows)


def carry(s,ds):
    stats = []
    with (ROOT/f'carry{s}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('scene repeat seed truth first second old corrected high no_carry raw_carry corrected_carry'.split())
        for seed in SEEDS:
            model = restore(seed)
            for r,d in enumerate(ds):
                a,b = d['action'].T
                old = d['pre'][:,1]
                new = model.correct(d['pre'][:,0],old)
                later = d['out'][torch.arange(N),1,b]
                raw = (later*old.clamp_min(1e-7).sqrt()).argmax(1)
                updated = (later*new.clamp_min(1e-7).sqrt()).argmax(1)
                y = d['y']
                high = old.amax(1)>=.9
                mask = high & (old.argmax(1)!=y)
                w.writerows(zip(range(s,s+N),[r]*N,[seed]*N,y.tolist(),a.tolist(),b.tolist(),
                                old.argmax(1).tolist(),new.argmax(1).tolist(),high.int().tolist(),
                                later.argmax(1).tolist(),raw.tolist(),updated.tolist()))
                stats.append(dict(no_carry=(later.argmax(1)!=y).float().mean(),raw=(raw!=y).float().mean(),
                                  corrected=(updated!=y).float().mean(),high_wrong=mask.sum(),
                                  still_wrong_raw=(mask&(raw!=y)).sum(),still_wrong_corrected=(mask&(updated!=y)).sum()))
    return average(stats)


@torch.no_grad()
def run(s,cuts):
    ds = [load(s,r) for r in range(R)]
    d = ds[0]
    for v in ds[1:]:
        torch.testing.assert_close(prefix(v),prefix(d))
        torch.testing.assert_close(v['y'],d['y'])
    y = d['y'].numpy()
    blocks = {}
    with (ROOT/f'{s}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('scene repeat method action truth twin raw guess raw_conf confidence release forced'.split())
        for k,a,net in plans(d,s):
            rows,guesses = [],[]
            for r,v in enumerate(ds):
                raw,g,p,c = decide(v,k,a,net)
                accept,forced = quota(c,cuts[k])
                assert (accept.reshape(-1,B).sum(1)==B//2).all()
                w.writerows(zip(range(s,s+N),[r]*N,[k]*N,a.tolist(),y,d['twins'].int().tolist(),
                                raw,g,p.tolist(),c.tolist(),accept.astype(int),forced.astype(int)))
                bad = g!=y
                fixed = (raw!=y)&~bad
                broken = (raw==y)&bad
                high = p>=.9
                rows.append(np.stack([bad,2*(bad&accept),2*accept,g!=raw,fixed,broken,
                                      high&(raw!=y),high&fixed,high&broken,high],1))
                guesses.append(g)
            z = np.mean(rows,0)
            n = z[:,0]*R
            same = (n==R)&(np.ptp(guesses,axis=0)==0)
            res = np.column_stack([z[:,0],n==R,n*(R-n)/6,z[:,1],same,(n==R)*z[:,2],z[:,3:]])
            blocks[k] = res.reshape(-1,B,len(FIELDS)).mean(1)
    stats = {}
    for k in METHODS:
        if k not in blocks:
            blocks[k] = np.mean([blocks[k+str(j)] for j in SEEDS],0)
        stats[k] = dict(zip(FIELDS,blocks[k].mean(0).tolist()))
    np.savez(ROOT/f'blocks{s}.npz',**blocks)
    result = dict(stats=stats,prediction=diagnostics(s,ds),carry=carry(s,ds))
    (ROOT/f'{s}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(s,stats['both']['wrong'],flush=True)


def summarize():
    m = {}
    for s in TEST:
        with np.load(ROOT/f'blocks{s}.npz') as f:
            m[s] = {k:f[k] for k in METHODS}
    ix = np.random.default_rng(26).integers(N//B,size=(3,10000,N//B))
    report = {}
    for k,j in [('mean','both'),('mean','switch'),('mean','correct'),('switch','both'),
                ('rank','both'),('full','both'),('rule','both')]:
        delta = np.stack([v[k]-v[j] for v in m.values()])
        draws = np.mean([a[b].mean(1) for a,b in zip(delta,ix)],0)
        results = np.vstack([delta.mean((0,1)),np.percentile(draws,[1.25,98.75],axis=0)]).T
        report[k+'-minus-'+j] = dict(zip(FIELDS,results.tolist()))
        if k=='mean' and j=='both':
            report['pass'] = bool((results[:2,1]>0).all() and (results[2:4,1]>=0).all()
                                  and (delta.mean(1)[:,:4]>=0).all())
    (ROOT/'paired.json').write_text(json.dumps(report,indent=2)+'\n')


@torch.no_grad()
def main():
    dev = data(DEV)
    cuts = {k:anchors(decide(dev,k,a,net)[-1]) for k,a,net in plans(dev)}
    (ROOT/'anchors.json').write_text(json.dumps(cuts,indent=2)+'\n')
    for s in TEST:
        run(s,cuts)
    summarize()


if __name__=='__main__':
    main()
