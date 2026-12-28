"""Validation-tuned geometric rule and selective six-hypothesis evaluation."""
import json
import csv
import numpy as np
import torch
from b31_model import ROOT,VARIANTS,SEEDS,read,features,scores,predict


def rule(x):
    d,u,v = [x[...,i] for i in range(3)]
    # Compare squared residuals to incoming and outgoing velocity extrapolation.
    # Linear terms depending only on the exit or entry cancel across permutations.
    return torch.stack([scores(-d.square()),scores(2*d*u),scores(2*d*v),scores(x[...,12])],-1)


def tune():
    x,y = read(340000)
    z = rule(features(x,'joint'))
    result = []
    for t in range(5):
        best = -1
        for u in (0,.5,1,1.5,2,3):
            for v in (0,.5,1,1.5,2,3):
                for w in (0,.1,.3,1,3,10):
                    cfg = [1.,u,v,w]
                    hits = ((z[:,t]@torch.tensor(cfg)).argmax(1)==y).sum().item()
                    if hits>best:
                        best = hits
                        choice = cfg
        result.append(choice)
    (ROOT/'rule.json').write_text(json.dumps(result,indent=2)+'\n')
    return torch.tensor(result)


def confidence_set(p):
    order = np.sort(p,axis=-1)[...,::-1]
    index = (order.cumsum(-1)<.95).sum(-1).clip(0,5)
    cutoff = np.take_along_axis(order,index[...,None],-1)
    return p>=cutoff-1e-7


def summarize(p,y):
    pred = p.argmax(-1)
    hit = pred==y[:,None]
    mask = p.max(-1)>=.90
    sets = confidence_set(p)
    contains = sets[np.arange(len(y))[:,None],np.arange(5),y[:,None]]
    ready = mask.any(1)
    first = mask.argmax(1)
    ok = hit[np.arange(len(y)),first]
    waiting = ~mask[:,0]&ready
    return dict(accuracy=hit.mean(0),coverage=mask.mean(0),wrong_accepted=(mask&~hit).mean(0),
                set_size=sets.sum(-1).mean(0),contains=contains.mean(0),
                any_release=ready.mean(),committed_wrong=(ready&~ok).mean(),
                delayed=waiting.mean(),delayed_correct=(waiting&ok).mean(),
                final_high_wrong=(mask[:,-1]&~hit[:,-1]).mean())


def group_stats(p,y):
    rows = [summarize(z,y) for z in p]
    d = {k:np.mean([r[k] for r in rows],0).tolist() for k in rows[0]}
    d['commit_error'] = d['committed_wrong']/d['any_release'] if d['any_release'] else None
    return d


def interval(x):
    delta = np.random.default_rng(31).choice(x,(10000,len(x))).mean(1)
    return [x.mean(),*np.percentile(delta,[1.25,98.75]).tolist()]


def evaluate(s,cfg):
    x,truth = read(s)
    y = truth.numpy()
    with np.load(ROOT/f'tracks{s}.npz') as data:
        family,twin,kind = [data[k] for k in ('seed','twin','kind')]
    probs = {}
    for k in VARIANTS:
        v = features(x,k)
        probs[k] = np.stack([predict(v,k,seed) for seed in SEEDS])
    np.savez_compressed(ROOT/f'posterior{s}.npz',**probs)
    z = rule(features(x,'joint'))
    choices = dict(order=np.zeros((len(y),5),int),velocity=(z[...,0]+z[...,1]).argmax(-1).numpy(),
                   rule=(z*cfg[None,:,None]).sum(-1).argmax(-1).numpy())
    correct = {k:(v==y[:,None]).astype(float) for k,v in choices.items()}
    correct.update({k:(v.argmax(-1)==y[None,:,None]).mean(0) for k,v in probs.items()})
    with (ROOT/f'decisions{s}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('family kind twin label seed frame order velocity rule joint confidence set_size set_mask'.split())
        for j,seed in enumerate(SEEDS):
            p = probs['joint'][j]
            sets = confidence_set(p)
            for t in range(5):
                w.writerows(zip(family,kind,twin.astype(int),y,[seed]*len(y),[18+t]*len(y),
                                *[a[:,t] for a in choices.values()],p[:,t].argmax(1),
                                p[:,t].max(1).tolist(),sets[:,t].sum(1),sets[:,t]@(2**np.arange(6))))
    groups = {}
    for name,mask in [('regular',kind==0),('regular_twin',(kind==0)&twin),
                      ('regular_distinct',(kind==0)&~twin),('matched_twin',kind==1),
                      ('matched_distinct',kind==2)]:
        acc = {k:v[mask].mean(0).tolist() for k,v in correct.items()}
        result = dict(n=int(mask.sum()),accuracy=acc,joint=group_stats(probs['joint'][:,mask],y[mask]))
        if name.startswith('regular'):
            delta = {k:interval((correct['joint']-correct[k])[mask,-1]) for k in correct if k!='joint'}
            delta['first'] = interval((correct['joint'][:,-1]-correct['joint'][:,0])[mask])
            result['joint_minus'] = delta
        groups[name] = result
    (ROOT/f'{s}.json').write_text(json.dumps(groups,indent=2)+'\n')
    print(s,groups['regular_twin']['joint_minus']['rule'],flush=True)


if __name__=='__main__':
    cfg = tune()
    for split in (350000,360000):
        evaluate(split,cfg)
