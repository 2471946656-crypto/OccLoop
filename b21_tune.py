"""Fit all non-neural choices on development only."""
import json
import itertools
import numpy as np
import torch
from b21_model import load,SEEDS,ROOT,observed,control,margin,restore,outcomes


def heuristic(prefix,pars):
    # Left vs right glare, and which camera is affected. Sign and offsets are tuned.
    if len(pars)==1:
        return torch.full((len(prefix),),pars[0],dtype=torch.long)
    mode,h,v,offset = pars
    im = prefix[:,2]
    if mode:
        im = (im>.93).float()
    signal = im.mean((-2,-1))
    dx = signal[:,0].mean(1)-signal[:,2].mean(1)
    dy = signal[:,:,1].mean(1)-signal[:,:,0].mean(1)
    return (h*dx>0).long()+2*(v*dy>offset).long()


def choices():
    return [[i] for i in range(4)]+[list(p) for p in itertools.product([0,1],[-1,1],[-1,1],[-.15,0,.15])]


def confidence(scores,rank):
    m = margin(scores)
    if rank=='margin':
        return m
    if rank=='spread':
        return m/scores.std(1).clamp_min(.001)
    if rank=='peak':
        return scores.max(1).values
    return (scores*10).softmax(1).max(1).values


def deploy_cut(conf):
    return float(conf.median())


def quality(z,conf,y):
    ok = z.argmax(1)==y
    order = conf.argsort(descending=True,stable=True)
    return [int(ok[order[:int(len(z)*r)]].sum()) for r in [.5,.75,1.]]


@torch.no_grad()
def tune():
    x,y,_ = load(231000)
    prefix = x[:,:3]
    acts = [heuristic(prefix,p) for p in choices()]
    indexes = torch.arange(len(x))
    obs = torch.cat([observed(x,torch.full((len(x),),i)) for i in range(4)])
    shortlist = []
    for m in ['average','min','weighted','trim','best']:
        for f in ['base','smooth','high','census','sym','symhigh']:
            for r in ([1,2] if f.startswith('sym') else [0,1,2]):
                scores = control(obs,m,f,r).reshape(4,len(x),6).transpose(0,1)
                # Rank configurations over all actions, before joint policy tuning.
                hits = int((scores.argmax(-1)==y[:,None]).sum())
                shortlist.append((hits,[m,f,r],scores))
    shortlist.sort(key=lambda row:row[0],reverse=True)
    best = None
    for hits,matcher,scores in shortlist[:12]:
        for p,a in zip(choices(),acts):
            z = scores[indexes,a]
            for rank in ('margin','peak','spread','softmax'):
                c = confidence(z,rank)
                q = quality(z,c,y)
                if best is None or q>best['hits']:
                    best = dict(hits=q,matcher=matcher,action=p,rank=rank,cut=deploy_cut(c))
    cfg = {'rule':best,'grid':[[n,m] for n,m,_ in shortlist]}
    scores = outcomes(x)
    for seed in SEEDS:
        model = restore(seed)
        k = str(seed)
        cfg[k] = {}
        for name,pool in [('fixed',range(4)),('expert',range(len(acts)))]:
            def metric(j):
                z = scores[indexes,acts[j]]
                return quality(z,model.judge(z)[0],y)
            j = max(pool,key=metric)
            z = scores[indexes,acts[j]]
            cfg[k][name] = dict(action=choices()[j],hits=metric(j),cut=deploy_cut(model.judge(z)[0]))
        a = model.choose(prefix)
        z = scores[indexes,a]
        c,ident = model.judge(z)
        cfg[k]['active'] = dict(hits=quality(z,c,y),cut=deploy_cut(c))
        cfg[k]['margin'] = dict(cut=deploy_cut(margin(z)))
        cfg[k]['distinct'] = dict(cut=deploy_cut(ident))
    (ROOT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(best,cfg['21'],flush=True)


if __name__=='__main__':
    tune()
