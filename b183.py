"""Equal-calibration trial. Replace wide admission only, keeping temporal weights frozen."""
import csv
import json
import numpy as np
import torch
from torch.nn import functional as F
from b18_model import mlp
from b182 import geometric,SEEDS,load,labels,ROOT,infer,score


def evidence(x,ang):
    t,v = x[:,:,0],x[:,:,1]
    f = 36/np.tan(np.deg2rad(18))
    a = np.deg2rad(ang)[:,None,None]
    y = (35.5-t[...,1])/f
    ratio = 1+y*np.sin(a)
    pos = np.stack([47.5+(t[...,0]-47.5)/ratio,35.5-f*y*np.cos(a)/ratio],-1)
    diff = np.linalg.norm(t[...,None,2:5]-v[...,None,:,2:5],axis=-1)
    dist = np.linalg.norm(pos[...,None,:]-v[...,None,:,:2],axis=-1)
    match = (diff+1e4*(v[...,None,:,5]==0)).argmin(-1)
    def select(z):
        return np.take_along_axis(z,match[...,None],axis=-1)[...,0]
    side_area = np.take_along_axis(v[...,5],match,axis=-1)
    features = np.stack([select(dist)/3,select(diff)/30,t[...,5]/60,side_area/60],-1)
    return torch.tensor(features,dtype=torch.float32)


def pooled(a,b):
    return [np.concatenate(pair) for pair in zip(load(a),load(b))]


def train():
    x,y,a = pooled(180000,187000)
    valid = x[:,:,0,:,5]>0
    inputs = evidence(x,a)[valid]
    truth = (labels(x,y)[valid]>=0).float()
    u,v,b = pooled(182000,189000)
    val = evidence(u,b)
    cfg = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = mlp(4)
        opt = torch.optim.AdamW(model.parameters(),lr=.008)
        for epoch in range(16):
            for ix in torch.randperm(len(inputs)).split(256):
                loss = F.binary_cross_entropy_with_logits(model(inputs[ix]).flatten(),truth[ix])
                opt.zero_grad()
                loss.backward()
                opt.step()
        np.savez(ROOT/f'pose{seed}.npz',**{k:p.numpy() for k,p in model.state_dict().items()})
        g = model(val).squeeze(-1).detach().numpy()
        t = labels(u,v).numpy()>=0
        cfg[str(seed)] = max(range(-5,6),key=lambda d:
            int((((g>=d)&(u[:,:,0,:,5]>0))==t).all((1,2)).sum()))
    (ROOT/'pose.json').write_text(json.dumps(cfg,indent=2)+'\n')


def gate(z,seed):
    model = mlp(4)
    with np.load(ROOT/f'pose{seed}.npz') as f:
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    return model(z).squeeze(-1).detach().numpy()


def evaluate(start):
    x,y,a = load(start)
    cfg = json.loads((ROOT/'wide.json').read_text())
    thresholds = json.loads((ROOT/'pose.json').read_text())
    _,d,c,*args = cfg['known']
    g,s = geometric(x,a,*args)
    z = x.copy()
    z[:,:,1] = np.roll(x[:,:,1],1,axis=0)
    paired,wrong,offset = evidence(x,a),evidence(z,a),evidence(x,a+5)
    records = {}
    with (ROOT/f'pose{start}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','method','entry','exit','links','localized','correct','false_new'])
        def add(k,p,q,r,t):
            records[k] = score(x,y,p,q,r,t,w,start,k)
        add('known',g,s,d,c)
        add('knownOffset',*geometric(x,a+5,*args),d,c)
        for i in SEEDS:
            k = str(i)
            _,wd,wc = cfg[k]
            wg,ws = infer(x,i,'wide')
            p = gate(paired,i)
            t = thresholds[k]
            add('wide'+k,wg,ws,wd,wc)
            add('pose'+k,p,ws,t,wc)
            add('shuffle'+k,gate(wrong,i),ws,t,wc)
            add('offset'+k,gate(offset,i),ws,t,wc)
            add('hybrid'+k,g,ws,d,wc)
            add('color'+k,p,s,t,c)
    def avg(m):
        if m in records:
            return records[m][:,1]
        return np.mean([records[m+str(i)][:,1] for i in SEEDS],0)
    out = {k:dict(zip(['localized','correct','false_new'],map(int,v.sum(0)))) for k,v in records.items()}
    stats = {}
    for k in ['known','hybrid','wide','color','shuffle','offset']:
        diff = avg('pose')-avg(k)
        draws = np.random.default_rng(18).choice(diff,(10000,len(diff))).mean(1)
        stats[k] = [float(diff.mean()),*np.percentile(draws,[1.25,98.75]).tolist()]
    (ROOT/f'pose{start}.json').write_text(json.dumps(dict(counts=out,paired=stats),indent=2)+'\n')
    print(start,{k:round(float(avg(k).mean()),4) for k in ['pose','knownOffset',*stats]},flush=True)


if __name__=='__main__':
    train()
    for s in (190000,191000):
        evaluate(s)
