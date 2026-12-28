"""Causal pair memory. Infer entry identity for each reappearing carrier."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b31_scene import ROOT,PERM,T
from b31_observe import VISIBLE

SEEDS = (31,32,33)
VARIANTS = ('motion','texture','top','joint')
P = torch.from_numpy(PERM)
STATIONS = torch.arange(3)
TIME = torch.tensor(T[VISIBLE],dtype=torch.float32)


def read(s):
    with np.load(ROOT/f'observed{s}.npz') as f:
        x = torch.from_numpy(f['measure'])
    with np.load(ROOT/f'tracks{s}.npz') as f:
        y = torch.from_numpy(f['label']).long()
    return x,y


def slope(x,t):
    if len(t)==1:
        return torch.zeros_like(x[:,0])
    w = t-t.mean()
    return (x*w[None,:,None]).sum(1)/w.square().sum()


def template(x):
    z = x[...,3:]
    z = F.normalize(z-z.mean(-1,keepdim=True),dim=-1)
    weights = x[...,2:3].square()
    return F.normalize((z*weights).sum(1),dim=-1)


def features(x,mode):
    # Centers are measured from the visible grayscale disks on the calibrated plane.
    if mode=='top':
        x = x[:,:,1:2]
    pos = x[...,0].mean(2)
    u = slope(pos[:,:5],TIME[:5])
    entry = pos[:,:5].mean(1)-TIME[:5].mean()*u
    old = template(x[:,:5])
    result = []
    for j in range(1,6):
        t = TIME[5:5+j]
        after = pos[:,5:5+j]
        v = slope(after,t)
        exit_pos = after.mean(1)-(t.mean()-1)*v
        d = exit_pos[:,:,None]-entry[:,None,:]
        vi = u[:,None,:].expand_as(d)
        vo = v[:,:,None].expand_as(d)
        # Displacements and velocity residuals are pairwise, never simulator velocities.
        f = [d,vi,vo,vi.abs(),vo.abs(),d.abs(),(d-vi).abs(),(d-vo).abs(),
             (d-.5*(vi+vo)).abs(),(vi-vo).abs(),d*vi,d*vo]
        new = template(x[:,5:5+j])
        sim = new@old.transpose(-1,-2)
        ref = old@old.transpose(-1,-2)
        sep = (ref.sum(-1)-1)/2
        app = [sim.mean(1),sim.amin(1),sim.amax(1),sim.mean(1).softmax(1),
               sep.mean(1)[:,None,:].expand_as(d)]
        clock = [torch.full_like(d,j/5)]
        features_j = f if mode=='motion' else app if mode=='texture' else f+app
        result.append(torch.stack(features_j+clock,-1))
    return torch.stack(result,1)


def scores(pair):
    # pair shape N,T,exit,entry
    return pair[:,:,STATIONS,P].sum(-1)


class Memory(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(dim,20),nn.SiLU())
        self.gru = nn.GRU(20,16,batch_first=True)
        self.out = nn.Linear(16,1)

    def forward(self,x):
        n,t = x.shape[:2]
        z = self.embed(x).permute(0,2,3,1,4).reshape(n*9,t,20)
        h,_ = self.gru(z)
        return scores(self.out(h).reshape(n,3,3,t).permute(0,3,1,2))


def loss(logits,y):
    return F.cross_entropy(logits.transpose(1,2),y[:,None].expand(-1,logits.shape[1]))


def train():
    x,y = read(330000)
    dev,dy = read(340000)
    for k in VARIANTS:
        raw = features(x,k)
        mu = raw.mean((0,1,2,3))
        sigma = raw.std((0,1,2,3)).clamp_min(.01)
        a = (raw-mu)/sigma
        b = (features(dev,k)-mu)/sigma
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = Memory(len(mu))
            opt = torch.optim.AdamW(net.parameters(),lr=.007)
            log = []
            best = float('inf')
            for epoch in range(28):
                net.train()
                for ix in torch.randperm(len(y)).split(120):
                    err = loss(net(a[ix]),y[ix])
                    opt.zero_grad()
                    err.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                    opt.step()
                net.eval()
                with torch.no_grad():
                    val = loss(net(b),dy).item()
                log.append(val)
                if val<best:
                    best = val
                    saved = {key:v.clone().numpy() for key,v in net.state_dict().items()}
            np.savez(ROOT/f'{k}{seed}.npz',history=log,mu=mu.numpy(),sigma=sigma.numpy(),
                     params=sum(p.numel() for p in net.parameters()),**saved)
            print(k,seed,round(best,4),flush=True)


@torch.no_grad()
def predict(f,k,seed):
    with np.load(ROOT/f'{k}{seed}.npz') as a:
        net = Memory(f.shape[-1])
        net.load_state_dict({key:torch.from_numpy(a[key]) for key in net.state_dict()})
        x = (f-torch.from_numpy(a['mu']))/torch.from_numpy(a['sigma'])
    return net.eval()(x).softmax(-1).numpy()


if __name__=='__main__':
    train()
