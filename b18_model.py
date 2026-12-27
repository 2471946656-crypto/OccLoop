"""Shared image proposals, learned cross-view admission and learned temporal affinity."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b18_scene import ROOT,SPLITS

torch.set_num_threads(2)
K = 7


def proposals(im):
    # Flat renderer. A color cluster is one proposal, with no access to object IDs.
    y,x = np.where(np.ptp(im,2)>33)
    c,idx,num = np.unique(im[y,x],axis=0,return_inverse=True,return_counts=True)
    idx = idx.ravel()
    z = np.column_stack([np.bincount(idx,x)/num,np.bincount(idx,y)/num,c,num])
    out = np.zeros((K,6),np.float32)
    keep = z[num>=4][:K]
    out[:len(keep)] = keep
    return out


def prepare(s):
    with np.load(ROOT/f'{s}.npz') as f:
        frames = f['frames'][:,[1,0,5,4]]
        points = f['points'][:,[0,2],1,:4]
        angles = f['angles']
    x = np.stack([proposals(im) for im in frames.reshape(-1,72,96,3)])
    x = x.reshape(-1,2,2,K,6)
    np.savez_compressed(ROOT/f'features{s}.npz',x=x,y=points,angles=angles)


def load(s):
    with np.load(ROOT/f'features{s}.npz') as f:
        return tuple(f[k] for k in ['x','y','angles'])


def labels(x,y):
    d = np.linalg.norm(x[:,:,0,:,None,:2]-y[:,:,None],axis=-1)
    d = np.where(y[:,:,None,:,0]>=0,d,1e3)
    return torch.from_numpy(np.where((d.min(-1)<=5)&(x[:,:,0,:,5]>0),d.argmin(-1),-1))


def mlp(n):
    return nn.Sequential(nn.Linear(n,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU(),nn.Linear(16,1))


def normalize(z):
    return (z-z.new_tensor([47.5,35.5,0,0,0,0]))/z.new_tensor([36,36,255,255,255,50])


class Gate(nn.Module):
    def __init__(self,mono=False,delta=False):
        super().__init__()
        self.mono,self.delta = mono,delta
        self.admit = mlp(6 if mono else 12+2*delta)
        self.link = mlp(5)

    def forward(self,x):
        t,v = normalize(x[:,:,0]),normalize(x[:,:,1])
        if self.mono:
            logits = self.admit(t).squeeze(-1)
        else:
            a,b = torch.broadcast_tensors(t.unsqueeze(-2),v.unsqueeze(-3))
            fields = [a[...,:2],b[...,:2],a[...,5:],b[...,5:],
                      (a[...,2:5]-b[...,2:5]).abs(),a[...,2:5]]
            if self.delta:
                fields.append((b[...,:2]-a[...,:2])*5)
            scores = self.admit(torch.cat(fields,-1)).squeeze(-1)
            logits = scores.masked_fill(v[...,None,:,5]<=0,-20.).amax(-1)
        def memory(z):
            rgb = z[...,2:5]
            return torch.cat([rgb/rgb.sum(-1,keepdim=True).clamp_min(.01),
                              rgb.mean(-1,keepdim=True),z[...,5:]],-1)
        a,b = memory(t[:,0,:,None]),memory(t[:,1,None,:])
        sim = self.link((a-b).abs()*5).squeeze(-1)
        return logits.masked_fill(t[...,5]<=0,-20.),sim


def fit(seed,mode):
    torch.manual_seed(seed)
    x,y,_ = load(180000)
    if mode=="wide":
        u,v,_ = load(187000)
        x,y = np.concatenate([x,u]),np.concatenate([y,v])
    ids = labels(x,y)
    data = torch.from_numpy(x)
    net = Gate(mode=='mono',mode in ('delta','wide'))
    opt = torch.optim.AdamW(net.parameters(),lr=.009)
    log = []
    for epoch in range(24):
        losses = []
        for ix in torch.randperm(len(x)).split(64):
            obs,z = data[ix],ids[ix]
            valid = obs[:,:,0,:,5]>0
            target = z>=0
            gate,sim = net(obs)
            mask = target[:,0,:,None]&target[:,1,None,:]
            same = z[:,0,:,None]==z[:,1,None,:]
            loss = F.binary_cross_entropy_with_logits(gate[valid],target[valid].float())
            if mask.any():
                loss = loss+F.binary_cross_entropy_with_logits(sim[mask],same[mask].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        log.append(np.mean(losses))
    print(mode,seed,log[-1],flush=True)
    np.savez(ROOT/f'{mode}{seed}.npz',loss=log,**{k:v.numpy() for k,v in net.state_dict().items()})


def restore(seed,mode):
    net = Gate(mode=='mono',mode in ('delta','wide'))
    with np.load(ROOT/f'{mode}{seed}.npz') as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
    return net.eval()


if __name__=='__main__':
    for s,n in SPLITS:
        prepare(s)
    for mode in ('mono','dual','delta','wide'):
        for seed in (18,19,20):
            fit(seed,mode)
