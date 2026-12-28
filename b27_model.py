"""Separate opportunity and direction learners; no changes to the matcher."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b25_model import prefix,restore as initial,SEEDS
from b27_bank import ROOT,TRAIN,R


def load(s,r):
    folder = ROOT.parent/'b26' if s in TRAIN else ROOT
    with np.load(folder/f'cache{s}_{r}.npz') as f:
        return {k:torch.from_numpy(f[k]) for k in f.files}


@torch.no_grad()
def inputs(d,base):
    x = prefix(d)
    p,g,u = base.plan(x)
    a = g.argmax(1)
    i = torch.arange(len(a))
    # Predicted statistics only. Permutation scores after the flash are excluded.
    z = torch.cat([x,g[:,:,None],u[:,:,None],(p[:,:,0]+p[:,:,5])[:,:,None]],-1)
    origin = z[i,a]
    alt = a[:,None]^torch.arange(1,4)
    others = z[i[:,None],alt]
    gate = torch.cat([origin,others.mean(1),others[:,:,30:].flatten(1)],1)
    route = torch.cat([origin[:,None].expand(-1,3,-1),others,torch.eye(3).expand(len(i),-1,-1)],2)
    return a,alt,gate,route,g


def labels(count,a,alt):
    i = torch.arange(len(a))
    before = count[i,a]
    after = count[i[:,None],alt]
    peak = after.max(1).values
    label = (before==0).long()*(1+(peak>0).long()+(peak>=3).long())
    return label,after


def sample(s,base):
    ds = [load(s,r) for r in range(R)]
    a,alt,x,z,_ = inputs(ds[0],base)
    counts = torch.stack([v['out'][:,0].argmax(2)==v['y'][:,None] for v in ds]).sum(0)
    return x,z,*labels(counts,a,alt)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(75,20),nn.SiLU(),nn.Linear(20,4))
        self.router = nn.Sequential(nn.Linear(69,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self,x,z):
        return self.gate(x),self.router(z).squeeze(-1)


def train():
    for seed in SEEDS:
        base = initial(seed)
        x,z,y,n = [torch.cat(v) for v in zip(*(sample(s,base) for s in TRAIN))]
        torch.manual_seed(seed)
        net = Policy()
        opt = torch.optim.AdamW(net.parameters(),lr=.004)
        history = []
        for epoch in range(42):
            losses = []
            for ix in torch.randperm(len(x)).split(120):
                gate,score = net(x[ix],z[ix])
                loss = F.cross_entropy(gate,y[ix])
                target = n[ix]/4
                w = 1+3*(y[ix]>0).float()
                point = F.binary_cross_entropy_with_logits(score,target,reduction='none').mean(1)
                pair = (target[:,:,None]-target[:,None,:]).clamp_min(0)
                order = F.softplus(score[:,None,:]-score[:,:,None])
                loss += ((point+(pair*order).sum((1,2)))*w).sum()/w.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            history.append(np.mean(losses))
        np.savez(ROOT/f'policy{seed}.npz',history=history,counts=torch.bincount(y).numpy(),
                 **{k:v.numpy() for k,v in net.state_dict().items()})
        print(seed,torch.bincount(y).tolist(),sum(p.numel() for p in net.parameters()),flush=True)


def restore(seed):
    net = Policy()
    with np.load(ROOT/f'policy{seed}.npz') as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
    return net.eval()


if __name__=='__main__':
    train()
