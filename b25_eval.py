"""Paired repeat evaluation. Store observable decisions separately from retrospective scores."""
import csv
import json
import numpy as np
import torch
from b23_model import data,DEV,estimate
from b24_train import restore as b24
from b25_model import load,restore,prefix,SEEDS
from b25_bank import TEST,N,R,ROOT
from b22_eval import quota,anchors,B

METHODS = ('rule','previous','rank','mean','risk','mean_gate','full')
FIELDS = ('wrong','disagreement','released_wrong','always_correct','protected','lost','kept','damage','repair')


def plans(d,split=None):
    yield 'rule',d['rule_action'],None
    yield 'previous',d['action'][:,0],None
    for seed in SEEDS:
        net = restore(seed)
        p,g,u = net.plan(prefix(d))
        if split:
            np.savez_compressed(ROOT/f'prediction{split}_{seed}.npz',p=p.numpy(),gain=g.numpy(),risk=u.numpy())
        a = g.argmax(1)
        b = (g-.75*u).argmax(1)
        yield f'rank{seed}',estimate(b24(seed),d,0)[2].argmax(1),None
        yield f'mean{seed}',a,None
        yield f'risk{seed}',b,None
        yield f'mean_gate{seed}',a,net
        yield f'full{seed}',b,net


def decide(d,k,a,net):
    idx = torch.arange(len(a))
    old = d['pre'][:,0]
    new = d['rule'] if k=='rule' else d['out'][idx,0,a]
    keep = net.retain(old,new) if net else torch.zeros(len(a),dtype=torch.bool)
    z = torch.where(keep[:,None],old,new)
    c = d['rank'] if k=='rule' else z.amax(1)
    return [t.numpy() for t in (new.argmax(1),z.argmax(1),keep,c)]


@torch.no_grad()
def calibrate():
    d = data(DEV)
    cuts = {k:anchors(decide(d,k,a,net)[-1]) for k,a,net in plans(d)}
    (ROOT/'anchors.json').write_text(json.dumps(cuts,indent=2)+'\n')
    return cuts


def distribution(s,ds):
    y = ds[0]['y'].numpy()
    before = ds[0]['pre'][:,0].argmax(1).numpy()==y
    count = np.sum([d['out'][:,0].argmax(2).numpy()==y[:,None] for d in ds],0)
    label = before[:,None]*5+count
    u = count*(4-count)/6
    prior = np.load(ROOT/'prior.npz')['freq']
    def nll(p):
        return -np.log(np.take_along_axis(p,label[...,None],-1).clip(1e-9)).mean()
    rows = []
    for seed in SEEDS:
        with np.load(ROOT/f'prediction{s}_{seed}.npz') as f:
            p,r = f['p'],f['risk']
        k = np.arange(10)%5
        const = prior @ (k*(4-k)/6)
        rows.append([nll(p),nll(np.broadcast_to(prior,p.shape)),r.mean(),u.mean(),
                     np.mean((r-u)**2),np.mean((const-u)**2)])
    return dict(zip(('nll','prior_nll','predicted','observed','mse','prior_mse'),np.mean(rows,0).tolist()))


@torch.no_grad()
def run(s,cuts):
    ds = [load(s,r) for r in range(R)]
    d = ds[0]
    for v in ds[1:]:
        torch.testing.assert_close(prefix(v),prefix(d))
        torch.testing.assert_close(v['y'],d['y'])
        torch.testing.assert_close(v['pre'][:,0],d['pre'][:,0])
    y,t = d['y'].numpy(),d['twins'].numpy()
    pre = d['pre'][:,0].argmax(1).numpy()
    blocks = {}
    with (ROOT/f'{s}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('scene repeat method action truth twin pre raw guess keep confidence release forced'.split())
        for k,a,net in plans(d,s):
            rows = []
            for r,v in enumerate(ds):
                raw,g,keep,c = decide(v,k,a,net)
                accept,forced = quota(c,cuts[k])
                assert (accept.reshape(-1,B).sum(1)==B//2).all()
                bad = g!=y
                rows.append(np.stack([bad,2*(bad&accept),keep&(raw!=y)&~bad,
                                      keep&(raw==y)&bad,keep,(pre==y)&bad,(pre!=y)&~bad],1))
                w.writerows(zip(range(s,s+N),[r]*N,[k]*N,a.tolist(),y,t.astype(int),pre,raw,g,
                                keep.astype(int),c.tolist(),accept.astype(int),forced.astype(int)))
            z = np.mean(rows,0)
            n = z[:,0]*R
            res = np.column_stack((z[:,0],n*(R-n)/6,z[:,1],n==0,z[:,2:]))
            blocks[k] = res.reshape(-1,B,len(FIELDS)).mean(1)
    stats = {}
    for k in METHODS:
        if k not in blocks:
            blocks[k] = np.mean([blocks[k+str(seed)] for seed in SEEDS],0)
        stats[k] = dict(zip(FIELDS,blocks[k].mean(0).tolist()))
    np.savez(ROOT/f'blocks{s}.npz',**blocks)
    report = dict(stats=stats,distribution=distribution(s,ds))
    (ROOT/f'{s}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(s,[(k,round(v['wrong'],4)) for k,v in stats.items()],flush=True)


def summarize():
    with_data = {}
    for s in TEST:
        with np.load(ROOT/f'blocks{s}.npz') as f:
            with_data[s] = {k:f[k] for k in METHODS}
    rng = np.random.default_rng(25)
    ix = rng.integers(N//B,size=(len(TEST),10000,N//B))
    report = {}
    for k,j in [('rank','full'),('rule','full'),('previous','full'),('mean','risk'),
                ('risk','full'),('mean','mean_gate'),('rank','mean')]:
        delta = np.stack([v[k]-v[j] for v in with_data.values()])
        draws = np.mean([a[b].mean(1) for a,b in zip(delta,ix)],0)
        results = np.vstack([delta.mean((0,1)),np.percentile(draws,[1.25,98.75],axis=0)]).T
        report[k+'-minus-'+j] = dict(zip(FIELDS,results.tolist()))
        if k=='rank' and j=='full':
            report['pass'] = bool(results[0,1]>0 and results[1,1]>=0 and (delta.mean(1)[:,:2]>=0).all())
    (ROOT/'paired.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    cuts = calibrate()
    for s in TEST:
        run(s,cuts)
    summarize()
