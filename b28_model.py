"""Conditional rescue and harm probabilities for all ordered light pairs."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b25_model import prefix
from b25_model import SEEDS,restore as initial
from b26_bank import TEST as EARLY
from b28_bank import ROOT,TRAIN,R

OFF = ~torch.eye(4,dtype=torch.bool)


def load(s,r):
    folder = ROOT.parent/('b26' if s in EARLY else 'b27' if s in TRAIN else 'b28')
    with np.load(folder/f'cache{s}_{r}.npz') as f:
        return {k:torch.from_numpy(f[k]) for k in f.files}


@torch.no_grad()
def inputs(d,base):
    x = prefix(d)
    p,g,u = base.plan(x)
    a = g.argmax(1)
    counts = p.reshape(len(x),4,2,5).sum(2)
    features = torch.cat([x,counts,g[:,:,None],u[:,:,None],(g==g.amax(1,keepdim=True)).float()[:,:,None]],2)
    return a,features


def state(n):
    return (n>0).long()+(n>=3).long()


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(38,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU())
        self.origin = nn.Linear(12,3)
        self.pair = nn.Sequential(nn.Linear(28,20),nn.SiLU(),nn.Linear(20,10))

    def forward(self,x):
        z = self.embed(x)
        idx = torch.arange(4)
        rel = F.one_hot(idx[:,None]^idx[None],4).float()
        pairs = torch.cat([z[:,:,None].expand(-1,-1,4,-1),z[:,None].expand(-1,4,-1,-1),
                           rel.expand(len(z),-1,-1,-1)],-1)
        out = self.pair(pairs)
        delta = out[:,:,:,9]
        return self.origin(z),out[:,:,:,:9].reshape(-1,4,4,3,3),(delta-delta.transpose(1,2))/2

    def predict(self,x,a):
        src,cond,delta = self(x)
        i = torch.arange(len(x))
        prior = src[i,a].softmax(-1)
        conditional = cond[i,a].softmax(-1)
        joint = prior[:,None,:,None]*conditional
        rescue = joint[:,:,0,2]
        harm = joint[:,:,2,0]
        return prior,conditional,rescue,harm,delta[i,a]


def sample(s,base):
    ds = [load(s,r) for r in range(R)]
    _,x = inputs(ds[0],base)
    n = torch.stack([v['out'][:,0].argmax(2)==v['y'][:,None] for v in ds]).sum(0)
    return x,n


def train():
    for seed in SEEDS:
        x,n = [torch.cat(v) for v in zip(*(sample(s,initial(seed)) for s in EARLY+TRAIN))]
        y = state(n)
        torch.manual_seed(seed)
        net = Model()
        opt = torch.optim.AdamW(net.parameters(),lr=.004)
        history = []
        for epoch in range(36):
            losses = []
            for ix in torch.randperm(len(x)).split(180):
                z = y[ix]
                src,cond,delta = net(x[ix])
                conditional = cond.gather(3,z[:,:,None,None,None].expand(-1,-1,4,1,3)).squeeze(3)
                target = z[:,None,:].expand(-1,4,-1)
                gain = (n[ix,None,:]-n[ix,:,None])/4
                loss = F.cross_entropy(src.flatten(0,1),z.flatten())
                loss += F.cross_entropy(conditional[:,OFF].reshape(-1,3),target[:,OFF].flatten())
                loss += F.mse_loss(delta[:,OFF],gain[:,OFF])
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            history.append(np.mean(losses))
        np.savez(ROOT/f'model{seed}.npz',history=history,**{k:v.numpy() for k,v in net.state_dict().items()})
        print(seed,history[-1],sum(p.numel() for p in net.parameters()),flush=True)


def restore(seed):
    net = Model()
    with np.load(ROOT/f'model{seed}.npz') as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
    return net.eval()


if __name__=='__main__':
    train()
