"""Predict repeat-count distributions, then arbitrate after the chosen observation."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b23_model import SEEDS
from b25_bank import ROOT,TRAIN,R


def load(s,r):
    directory = ROOT.parent/'b24' if s in TRAIN else ROOT
    with np.load(directory/f'cache{s}_{r}.npz') as f:
        return {k:torch.from_numpy(f[k]) for k in f.files}


def prefix(d):
    top = d['pre'][:,0].topk(3).values
    common = torch.cat([top,d['ctx']],1)
    return torch.cat([d['prefix'],common[:,None].expand(-1,4,-1)],2)


def evidence(old,new):
    # Only the probe and the selected action are required at inference.
    a = old.argmax(-1,keepdim=True)
    b = new.argmax(-1,keepdim=True)
    return torch.cat([old.topk(3).values,new.topk(3).values,old.gather(-1,b),
                      new.gather(-1,a),(old*new).sum(-1,keepdim=True),
                      (old-new).abs().sum(-1,keepdim=True)],-1)


def targets(s):
    records = [load(s,r) for r in range(R)]
    d = records[0]
    y = d['y']
    new = torch.stack([v['out'][:,0] for v in records],1)
    old = d['pre'][:,0,None,None].expand_as(new)
    before = old.argmax(-1)
    after = new.argmax(-1)
    ok = before==y[:,None,None]
    right = after==y[:,None,None]
    joint = 5*ok[:,0].long()+right.sum(1)
    mask = before!=after
    gate = torch.where(ok,0,torch.where(right,1,2))
    return prefix(d),joint,evidence(old[mask],new[mask]),gate[mask]


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.dist = nn.Sequential(nn.Linear(30,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,10))
        self.gate = nn.Sequential(nn.Linear(10,12),nn.SiLU(),nn.Linear(12,3))

    def plan(self,x):
        p = self.dist(x).softmax(-1)
        k = torch.arange(10)%5
        gain = p @ (k/4-(torch.arange(10)>=5).float())
        disagreement = p @ (k*(4-k)/6)
        return p,gain,disagreement

    def retain(self,old,new):
        prob = self.gate(evidence(old,new)).softmax(-1)
        return (old.argmax(1)!=new.argmax(1)) & (prob[:,0]>prob[:,1]+.05)


def train():
    x,label,views,target = [torch.cat(v) for v in zip(*(targets(s) for s in TRAIN))]
    np.savez(ROOT/'prior.npz',freq=torch.bincount(label.flatten(),minlength=10).numpy()/label.numel())
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Policy()
        opt = torch.optim.AdamW(net.parameters(),lr=.005)
        history = []
        for epoch in range(42):
            losses = []
            for ix in torch.randperm(len(x)).split(120):
                p,g,_ = net.plan(x[ix])
                z = label[ix]
                diff = ((z%5)[:,:,None]-(z%5)[:,None,:])/4
                w = diff.clamp_min(0)
                pair = F.softplus(-5*(g[:,:,None]-g[:,None,:]))
                loss = F.nll_loss(p.flatten(0,1).clamp_min(1e-9).log(),z.flatten())
                loss += .5*(pair*w).sum()/w.sum().clamp_min(1)
                j = torch.randint(len(target),(512,))
                loss += F.cross_entropy(net.gate(views[j]),target[j])
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            history.append(np.mean(losses))
        np.savez(ROOT/f'policy{seed}.npz',history=history,**{k:v.numpy() for k,v in net.state_dict().items()})
        print(seed,history[-1],sum(p.numel() for p in net.parameters()),flush=True)


def restore(seed):
    net = Policy()
    with np.load(ROOT/f'policy{seed}.npz') as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
    return net.eval()


if __name__=='__main__':
    train()
