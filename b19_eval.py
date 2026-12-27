"""Freeze on development, bootstrap by independent eight-transfer sequence."""
import csv
import json
import numpy as np
import torch
from b17_eval import assess,assign
from b19_net import ROOT,T,SEEDS,GRID,labels,load,votes,restore,evidence,chroma


def bayes(h,width,beta,mix):
    # Robust transition with an explicit jump probability.
    jump = (GRID[:,None]-GRID).square()
    trans = (-.5*jump/width**2).softmax(1)*(1-mix)+mix/len(GRID)
    p = torch.ones(len(h)//T,len(GRID))/len(GRID)
    out = []
    for q in h.reshape(-1,2*T,len(GRID)).unbind(1):
        p = ((p@trans).log()+beta*q).softmax(1)
        out.append(p@GRID)
    return torch.stack(out,1).reshape(-1,2)


def traditional(x,theta,weight,limit):
    e,_ = evidence(x,theta)
    g = -(3*e[...,0]+weight*e[...,1])
    return g.masked_fill(x[:,:,0,:,5]>limit,-1000).numpy()


def association(x,size,shape):
    t = x[:,:,0]
    c = chroma(t[...,2:5])*255
    def diff(z):
        return (z[:,0,:,None]-z[:,1,None,:]).abs()
    return -(diff(c).norm(dim=-1)+size*diff(t[...,5].clamp_min(1).log())
             +shape*diff(t[...,6:9]).norm(dim=-1)).numpy()


def score(x,y,g,s,d,c,writer=None,start=0,key='',a=None):
    results = []
    for i,(u,v) in enumerate((g>=d)&(x[:,:,0,:,5]>0)):
        p,q = x[i,0,0,u,:2],x[i,1,0,v,:2]
        links = assign(s[i][u][:,v]-c)
        res = assess((p,q,links),y[i])
        if writer:
            writer.writerow([start+i,key,*a[i].tolist(),p.tolist(),q.tolist(),list(links),*res])
        results.append(res)
    return np.array(results)


@torch.no_grad()
def tune():
    x,y,a = load(202000)
    t = torch.from_numpy(x)
    h = votes(t)
    target = labels(x,y).numpy()>=0
    valid = x[:,:,0,:,5]>0
    def loc(g,d):
        return int((((g>=d)&valid)==target).all((1,2)).sum())
    def match(g,s,d,cs):
        return max((int(score(x,y,g,s,d,c)[:,1].sum()),c) for c in cs)
    cfg = {}
    def error(par):
        return float(np.abs(bayes(h,*par).numpy()-a[:,None]).mean())
    params = min(([w,b,m] for w in [1,2,4,8] for b in [3,8,16,32]
                  for m in [.01,.12,.5,1]),key=error)
    ang = bayes(h,*params)
    options = []
    for weight in [.25,.5,1,2]:
        for limit in [75,90,110,300]:
            g = traditional(t,ang,weight,limit)
            options.extend((loc(g,d),weight,limit,d) for d in [-1.5,-2,-2.5,-3,-3.5,-4,-5,-6])
    _,w,l,d = max(options)
    g = traditional(t,ang,w,l)
    n,c,size,shape = max((*match(g,association(t,size,shape),d,[-12,-18,-24,-30,-40,-50,-60,-80,-100]),size,shape)
                          for size in [0,10,25,40,60,80,110] for shape in [0,12,30,50])
    cfg['rule'] = [n,params,w,l,d,c,size,shape]
    for seed in SEEDS:
        for mode in ['loop','raw','reset']:
            model = restore(seed,mode=='raw')
            _,g,s = model(t,h,reset=mode=='reset',raw=mode=='raw')
            g,s = g.numpy(),s.numpy()
            d = max([-4,-3,-2,-1,-.5,0,.5,1,2,3,4],key=lambda cut:loc(g,cut))
            n,c = match(g,s,d,range(-3,4))
            cfg[mode+str(seed)] = [n,d,c]
    (ROOT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(cfg,flush=True)


def interval(diff):
    # Treat a full trajectory as the sampling unit.
    blocks = diff.reshape(-1,T).mean(1)
    draws = np.random.default_rng(19).choice(blocks,(10000,len(blocks))).mean(1)
    return [float(blocks.mean()),*np.percentile(draws,[1.25,98.75]).tolist()]


@torch.no_grad()
def run(split,full=True):
    start = int(str(split).split('_')[0])
    cfg = json.loads((ROOT/'config.json').read_text())
    x,y,a = load(split)
    t = torch.from_numpy(x)
    h = votes(t)
    _,par,w,l,d,c,size,shape = cfg['rule']
    ang = bayes(h,*par)
    truth = torch.tensor(a,dtype=torch.float32)[:,None].expand(-1,2)
    fixed = torch.full_like(truth,38)
    rg = traditional(t,ang,w,l)
    rs = association(t,size,shape)
    results,stats = {},{}
    with (ROOT/f'{split}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','method','inAngle','outAngle','entry','exit','links','localized','correct','false_new'])
        def add(k,theta,g,s,det,cut):
            a_hat = theta.numpy()
            r = score(x,y,g,s,det,cut,writer,start,k,a_hat)
            err = np.abs(a_hat-a[:,None])
            results[k] = (r[:,1],err.mean(1))
            stats[k] = dict(localized=int(r[:,0].sum()),correct=int(r[:,1].sum()),false_new=int(r[:,2].sum()),
                mae=float(err.mean()),first=float(err[::T,0].mean()),mid=float(err[4::T,0].mean()))
        add('rule',ang,rg,rs,d,c)
        if full:
            add('fixed',fixed,traditional(t,fixed,w,l),rs,d,c)
            add('oracleRule',truth,traditional(t,truth,w,l),rs,d,c)
        for seed in SEEDS:
            k = str(seed)
            model = restore(seed)
            theta,g,s = model(t,h)
            _,det,cut = cfg['loop'+k]
            add('loop'+k,theta,g.numpy(),s.numpy(),det,cut)
            add('hybrid'+k,ang,rg,s.numpy(),d,cut)
            if full:
                add('ruleLink'+k,theta,g.numpy(),rs,det,c)
                add('oracle'+k,truth,model(t,h,oracle=truth)[1].numpy(),s.numpy(),det,cut)
                add('bayes'+k,ang,model(t,h,oracle=ang)[1].numpy(),s.numpy(),det,cut)
                for mode in ['reset','raw']:
                    m = restore(seed,mode=='raw')
                    aa,gg,ss = m(t,h,reset=mode=='reset',raw=mode=='raw')
                    add(mode+k,aa,gg.numpy(),ss.numpy(),*cfg[mode+k][1:])
    def avg(k,col):
        if k in results:
            return results[k][col]
        return np.mean([results[k+str(i)][col] for i in SEEDS],0)
    keys = ['rule','hybrid','loop']
    if full:
        keys += ['fixed','oracleRule','ruleLink','oracle','bayes','reset','raw']
    summary = {k:[round(float(avg(k,j).mean()),6) for j in (0,1)] for k in keys}
    paired = {k:[interval(avg('loop',j)-avg(k,j)) for j in (0,1)] for k in keys}
    (ROOT/f'{split}.json').write_text(json.dumps(dict(summary=summary,counts=stats,paired=paired),indent=2)+'\n')
    print(split,summary,flush=True)
    return {k:avg(k,0) for k in keys}


if __name__=='__main__':
    tune()
    for s in (203000,204000):
        run(s)
