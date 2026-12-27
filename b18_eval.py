"""Development calibration and paired complete-episode tests."""
import csv
import json
import numpy as np
import torch
from b17_eval import assign,assess
from b18_model import ROOT,restore,load,labels

SEEDS = [18,19,20]


def rule(x,angle,size):
    t,v = x[:,:,0],x[:,:,1]
    f = 36/np.tan(np.deg2rad(18))
    a = np.deg2rad(np.asarray(angle)).reshape(-1,1,1)
    dy = (35.5-t[...,1])/f
    ratio = 1+dy*np.sin(a)
    uv = np.stack([47.5+(t[...,0]-47.5)/ratio,35.5-f*dy*np.cos(a)/ratio],-1)
    residual = np.linalg.norm(uv[...,None,:]-v[...,None,:,:2],axis=-1)
    diff = np.linalg.norm(t[...,None,2:5]-v[...,None,:,2:5],axis=-1)
    gate = -np.where(v[...,None,:,5]>0,residual+.4*diff,1e4).min(-1)
    c = t[...,2:5]
    c = c/(c.sum(-1,keepdims=True)+1)*255
    area = t[...,5].clip(1)
    cost = np.linalg.norm(c[:,0,:,None]-c[:,1,None,:],axis=-1)
    cost += size*np.abs(np.log(area[:,0,:,None]/area[:,1,None,:]))
    return gate,-cost


@torch.no_grad()
def infer(x,seed,mode):
    return tuple(z.numpy() for z in restore(seed,mode)(torch.from_numpy(x)))


def score(x,y,gate,sim,d,c,writer=None,start=0,name=''):
    keep = (gate>=d)&(x[:,:,0,:,5]>0)
    rows = []
    for i,(u,v) in enumerate(keep):
        a,b = x[i,0,0,u,:2],x[i,1,0,v,:2]
        links = assign(sim[i][u][:,v]-c)
        res = assess((a,b,links),y[i])
        rows.append(res)
        if writer:
            writer.writerow([start+i,name,a.tolist(),b.tolist(),list(links),*res])
    return np.array(rows)


def calibrate():
    x,y,ang = load(182000)
    target = labels(x,y).numpy()>=0
    valid = x[:,:,0,:,5]>0
    def tune(g,s,ds,cs):
        def local(d):
            return int((((g>=d)&valid)==target).all((1,2)).sum())
        d = max(ds,key=local)
        ok,c = max((int(score(x,y,g,s,d,c)[:,1].sum()),c) for c in cs)
        return [ok,d,c]
    cfg = {}
    for mode in ['dual','mono','delta']:
        for seed in SEEDS:
            g,s = infer(x,seed,mode)
            cfg[mode+str(seed)] = tune(g,s,[-4,-3,-2,-1,-.5,0,.5,1,2,3,4],[-3,-2,-1,0,1,2,3])
    for key,angles in [('fixed',[32,36,40]),('calibrated',[None])]:
        options = []
        for a in angles:
            for size in [0,10,25,40,60]:
                g,s = rule(x,ang if a is None else a,size)
                options.append(tune(g,s,[-1,-1.5,-2,-2.5,-3,-4,-5,-6],[-12,-18,-24,-30,-40,-50,-65])+[a,size])
        cfg[key] = max(options,key=lambda r:r[0])
    (ROOT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    return cfg


def run(start,cfg):
    x,y,ang = load(start)
    swapped = x.copy()
    swapped[:,:,1] = np.roll(x[:,:,1],1,axis=0)
    results = {}
    with (ROOT/f'{start}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','method','entry','exit','links','localized','correct','false_new'])
        def add(name,g,s,d,c):
            results[name] = score(x,y,g,s,d,c,w,start,name)
        for m in ('fixed','calibrated'):
            _,d,c,a,size = cfg[m]
            add(m,*rule(x,ang if a is None else a,size),d,c)
        for mode in ['mono','dual','delta']:
            for seed in SEEDS:
                k = mode+str(seed)
                _,d,c = cfg[k]
                g,s = infer(x,seed,mode)
                add(k,g,s,d,c)
                if mode=='delta':
                    add('swap'+str(seed),infer(swapped,seed,mode)[0],s,d,c)
                    _,_,rc,_,size = cfg['calibrated']
                    add('color'+str(seed),g,rule(x,ang,size)[1],d,rc)
    out = {k:dict(zip(['localized','correct','false_new'],map(int,v.sum(0)))) for k,v in results.items()}
    def avg(m):
        if m in ['fixed','calibrated']:
            return results[m][:,1]
        return np.mean([results[m+str(i)][:,1] for i in SEEDS],0)
    paired = {}
    for k in ['mono','dual','swap','color','fixed','calibrated']:
        dif = avg('delta')-avg(k)
        draws = np.random.default_rng(18).choice(dif,(10000,len(dif))).mean(1)
        paired[k] = [float(dif.mean()),*np.percentile(draws,[1.25,98.75]).tolist()]
    (ROOT/f'{start}.json').write_text(json.dumps(dict(counts=out,paired=paired),indent=2)+'\n')
    print(start,{k:round(avg(k).sum(),2) for k in [*paired,'delta']},flush=True)


if __name__=='__main__':
    config = calibrate()
    for start in [183000,184000]:
        run(start,config)
