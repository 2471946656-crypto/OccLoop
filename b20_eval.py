"""Shared six-permutation scoring, development selection, paired tests."""
import csv
import json
import numpy as np
import torch
from torch.nn import functional as F
from b20_net import ROOT,load,restore,norm,assignment,SEEDS,PERM


def compose(x,method):
    if method=='min':
        z = norm(x.amin(3))
    elif method=='trim':
        z = norm(x).sort(3).values[:,:,:,1:3].mean(3)
    elif method=='weighted':
        w = (1-x.clamp(0,1))**2
        z = (norm(x)*w).sum(3)/(w.sum(3)+1e-5)
    elif method=='average':
        z = norm(x).mean(3)
    elif method=='best':
        i = (x>.92).float().mean((-1,-2)).argmin(3)
        z = x.gather(3,i[...,None,None,None].expand(-1,-1,-1,1,12,12)).squeeze(3)
    return z


def classical(x,method,filtering,radius):
    z = compose(x,method).reshape(-1,1,12,12)
    if filtering=='high':
        z = z-F.avg_pool2d(z,5,1,2,count_include_pad=False)
    elif filtering=='census':
        z = (F.unfold(z,3,padding=1).reshape(-1,9,12,12)>z).float()
    elif filtering=='smooth':
        z = F.avg_pool2d(z,3,1,1,count_include_pad=False)
    z = z.reshape(len(x),2,3,-1,12,12)
    def vec(a):
        return F.normalize(norm(a).flatten(-3),dim=-1)
    q = vec(z[:,1,:,:,radius:12-radius,radius:12-radius])
    ref = torch.stack([vec(z[:,0,:,:,i:i+12-2*radius,j:j+12-2*radius])
                       for i in range(2*radius+1) for j in range(2*radius+1)],1)
    sim = (q[:,None]@ref.transpose(-1,-2)).amax(1)
    return assignment(sim)


def tune():
    x,y,_ = load(211000)
    u,v,_ = load(216000)
    x,y = torch.cat([x,u]),torch.cat([y,v])
    options = []
    for method in ['min','trim','weighted','average','best']:
        for filtering in ['base','smooth','high','census']:
            for r in (0,1,2):
                pred = classical(x,method,filtering,r)
                n = int((pred.argmax(-1)==y).sum())
                options.append([n,method,filtering,r])
    options.sort(reverse=True)
    (ROOT/'config.json').write_text(json.dumps(options,indent=2)+'\n')
    print(options[:4],flush=True)


def ci(d):
    sample = np.random.default_rng(20).choice(d,(10000,len(d))).mean(1)
    return [float(np.mean(d)),*np.percentile(sample,[1.25,98.75]).tolist()]


def report(tag,pred,y,quality,primary='surface',prefix=''):
    ok,stat = {},{}
    with (ROOT/f'{prefix}{tag}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','method','truth','guess','margin','correct','scores'])
        for k,z in pred.items():
            guess = z.argmax(-1)
            margin = z.topk(2).values.diff(dim=1).neg().flatten()
            ok[k] = (guess==y).numpy().astype(float)
            for i in range(len(y)):
                w.writerow([int(str(tag).split('_')[0])+i,k,int(y[i]),int(guess[i]),
                            float(margin[i]),int(ok[k][i]),z[i].tolist()])
            stat[k] = int(ok[k].sum())
    groups = sorted(set(k.rstrip('0123456789') for k in pred))
    def avg(k):
        return ok[k] if k in ok else np.mean([ok[k+str(i)] for i in SEEDS],0)
    rates = {k:float(avg(k).mean()) for k in groups}
    effects = {k:ci(avg(primary)-avg(k)) for k in groups if k!=primary}
    data = dict(n=len(y),counts=stat,rates=rates,paired=effects,quality=quality)
    (ROOT/f'{prefix}{tag}.json').write_text(json.dumps(data,indent=2)+'\n')
    print(prefix,tag,{k:round(v,4) for k,v in rates.items()},flush=True)
    return {k:avg(k) for k in groups}


def infer(model,x,flat=False):
    return [torch.cat(arr) for arr in zip(*(model(v,flat=flat) for v in x.split(48)))]


@torch.no_grad()
def run(tag):
    x,y,clean = load(tag)
    cfg = json.loads((ROOT/'config.json').read_text())[0][1:]
    pred = dict(rule=classical(x,*cfg))
    metrics = dict(near_white=float((x>.96).float().mean()))
    for i in SEEDS:
        model = restore(i)
        z,detail,glare = infer(model,x)
        pred[f'surface{i}'] = z
        pred[f'flat{i}'] = infer(model,x,True)[0]
        pred[f'mono{i}'] = infer(model,x[:,:,:,1::2])[0]
        pred[f'id{i}'] = infer(restore(i,'id'),x)[0]
        metrics[str(i)] = dict(grain_corr=float((norm(detail)*norm(clean)).mean()),
                               proxy_mae=float((glare.sigmoid()-(x>.96).float()).abs().mean()))
    return report(tag,pred,y,metrics)


if __name__=='__main__':
    tune()
    for s in (212000,213000,215000):
        run(s)
