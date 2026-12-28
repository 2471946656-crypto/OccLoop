"""Same B28 network. Target the effect relative to the actual frozen initial action."""
import numpy as np
import torch
from torch.nn import functional as F
from b28_model import EARLY,TRAIN,Model,SEEDS,inputs,initial,restore as previous,load as prior,state
from b29_bank import ROOT,CAL,R


def load(s,r):
    if s in EARLY+TRAIN+CAL:
        return prior(s,r)
    with np.load(ROOT/f'cache{s}_{r}.npz') as f:
        return {k:torch.from_numpy(f[k]) for k in f.files}


def observations(s):
    ds = [load(s,r) for r in range(R)]
    d = ds[0]
    for v in ds[1:]:
        for k in ('prefix','ctx','y','twins'):
            torch.testing.assert_close(v[k],d[k])
        torch.testing.assert_close(v['pre'][:,0],d['pre'][:,0])
    return d,torch.stack([v['out'][:,0] for v in ds])


def effect(n,a,b):
    i = np.arange(len(a))
    old,new = n[i,a],n[i,b]
    return np.column_stack([(new-old)/4,((old==0)&(new>=3)).astype(float)-((new==0)&(old>=3))])


def train():
    scenes = [observations(s) for s in EARLY+TRAIN]
    n = torch.cat([(out.argmax(-1)==d['y'][:,None]).sum(0) for d,out in scenes])
    y = state(n)
    for seed in SEEDS:
        base = initial(seed)
        a,x = [torch.cat(v) for v in zip(*(inputs(d,base) for d,_ in scenes))]
        model = previous(seed).train()
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(model.parameters(),lr=.0015)
        log = []
        for epoch in range(18):
            losses = []
            for ix in torch.randperm(len(x)).split(180):
                i = torch.arange(len(ix))
                source = a[ix]
                mask = torch.arange(4)[None,:]!=source[:,None]
                old = y[ix,source]
                z = y[ix]
                delta = (n[ix]-n[ix,source,None])/4
                net = ((old[:,None]==0)&(z==2)).float()-((old[:,None]==2)&(z==0)).float()
                p,c,r,h,g = model.predict(x[ix],source)
                loss = 4*F.mse_loss(g[mask],delta[mask])+2*F.mse_loss((r-h)[mask],net[mask])
                loss += .25*F.nll_loss(p.clamp_min(1e-8).log(),old)
                cond = c[i,:,old]
                loss += .25*F.nll_loss(cond[mask].clamp_min(1e-8).log(),z[mask])
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            log.append(np.mean(losses))
        np.savez(ROOT/f'model{seed}.npz',history=log,**{k:v.numpy() for k,v in model.state_dict().items()})
        print(seed,log[-1],sum(p.numel() for p in model.parameters()),flush=True)


def restore(seed):
    model = Model()
    with np.load(ROOT/f'model{seed}.npz') as f:
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
    return model.eval()


if __name__=='__main__':
    train()
