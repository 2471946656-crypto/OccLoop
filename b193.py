"""Follow-up with paired intervals on matched background, light, finish and angle interventions."""
import csv
import json
import numpy as np
import torch
from b192 import trained,paired,prior,json_cfg
from b19_net import ROOT,T,SEEDS,labels,load,votes,restore,chroma
from b19_eval import bayes,score,interval,traditional,association

CASES = ['205000','205000_neutral','205000_matte','205000_unity','205000_fixed']


def assoc(t,size,shape,hue):
    s = association(t,size,shape)
    rgb = t[:,:,0,:,2:5]
    code = chroma(rgb-rgb.amin(-1,keepdim=True))
    return s-hue*(code[:,0,:,None]-code[:,1,None,:]).norm(dim=-1).numpy()


@torch.no_grad()
def tune():
    x,y,a = paired(202000)
    t = torch.from_numpy(x)
    h = votes(t)
    valid = x[:,:,0,:,5]>0
    target = labels(x,y).numpy()>=0
    def loc(g,d):
        return int((((g>=d)&valid)==target).all((1,2)).sum())
    def best(g,s,d,cs):
        return max((int(score(x,y,g,s,d,c)[:,1].sum()),c) for c in cs)
    cfg = {}
    def err(p):
        return np.abs(bayes(h,*p).numpy()-a[:,None]).mean()
    p = min(([w,b,m] for w in [1,2,4,8] for b in [3,8,16,32] for m in [.01,.12,.5,1]),key=err)
    theta = bayes(h,*p)
    options = []
    for weight in [.25,.5,1,2]:
        for limit in [75,90,110,300]:
            g = traditional(t,theta,weight,limit)
            options.extend((loc(g,d),weight,limit,d) for d in [-1.5,-2,-2.5,-3,-3.5,-4,-5,-6])
    _,w,l,d = max(options)
    g = traditional(t,theta,w,l)
    candidates = []
    for size in [25,60,110,160,230,320,450]:
        for shape in [0,30]:
            for hue in [0,50]:
                s = assoc(t,size,shape,hue)
                candidates.append((*best(g,s,d,[-24,-30,-40,-50,-60,-75,-90,-120,-160]),size,shape,hue))
    n,c,size,shape,hue = max(candidates)
    cfg['strong'] = [n,p,w,l,d,c,size,shape,hue]
    for seed in SEEDS:
        r = restore(seed).estimate(h)
        for name in ['fuse','free']:
            _,g,s,_ = trained(name,seed)(t,r,prior(h),h)
            g,s = g.numpy(),s.numpy()
            d = max([-4,-3,-2,-1,-.5,0,.5,1,2,3,4],key=lambda cut:loc(g,cut))
            n,c = best(g,s,d,range(-3,4))
            cfg[name+str(seed)] = [n,d,c]
    (ROOT/'follow.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(cfg,flush=True)


@torch.no_grad()
def run(split):
    cfg = json.loads((ROOT/'follow.json').read_text())
    old = json.loads((ROOT/'config.json').read_text())
    x,y,a = load(split)
    t = torch.from_numpy(x)
    h = votes(t)
    b = prior(h)
    _,p,w,l,d,c,size,shape,hue = cfg['strong']
    theta = bayes(h,*p)
    g,s = traditional(t,theta,w,l),assoc(t,size,shape,hue)
    stats,rows = {},{}
    with (ROOT/f'{split}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','method','inAngle','outAngle','entry','exit','links','localized','correct','false_new'])
        def add(k,ang,gate,sim,det,cut):
            guess = ang.numpy()
            res = score(x,y,gate,sim,det,cut,writer,int(str(split).split('_')[0]),k,guess)
            err = np.abs(guess-a[:,None])
            rows[k] = np.stack([res[:,1],err.mean(1)],1)
            stats[k] = dict(localized=int(res[:,0].sum()),correct=int(res[:,1].sum()),
                            false_new=int(res[:,2].sum()),mae=float(err.mean()))
        add('strong',theta,g,s,d,c)
        _,_,w0,l0,d0,c0,size0,shape0 = json_cfg()
        add('rule',b,traditional(t,b,w0,l0),association(t,size0,shape0),d0,c0)
        for seed in SEEDS:
            k = str(seed)
            r,og,os = restore(seed)(t,h)
            add('loop'+k,r,og.numpy(),os.numpy(),*old['loop'+k][1:])
            for name in ['free','fuse']:
                model = trained(name,seed)
                ang,gate,sim,_ = model(t,r,b,h)
                det,cut = cfg[name+k][1:]
                add(name+k,ang,gate.numpy(),sim.numpy(),det,cut)
            add('ruleLink'+k,ang,gate.numpy(),s,det,c)
            add('onlyBayes'+k,b,model(t,b,b,h)[1].numpy(),sim.numpy(),det,cut)
            add('onlyGRU'+k,r,model(t,r,r,h)[1].numpy(),sim.numpy(),det,cut)
    names = ['strong','rule','loop','free','fuse','ruleLink','onlyBayes','onlyGRU']
    vals = {k:rows[k] if k in rows else np.mean([rows[k+str(i)] for i in SEEDS],0) for k in names}
    summary = {k:v.mean(0).round(6).tolist() for k,v in vals.items()}
    effects = {k:[interval(vals['fuse'][:,j]-v[:,j]) for j in (0,1)] for k,v in vals.items()}
    (ROOT/f'{split}.json').write_text(json.dumps(dict(counts=stats,summary=summary,paired=effects),indent=2)+'\n')
    print(split,summary,flush=True)
    return vals


def evaluate():
    base = run(CASES[0])
    effects = {}
    for tag in CASES[1:]:
        alt = run(tag)
        effects[tag] = {k:interval(alt[k][:,0]-v[:,0]) for k,v in base.items()}
    (ROOT/'changes.json').write_text(json.dumps(effects,indent=2)+'\n')


if __name__=='__main__':
    tune()
    evaluate()
