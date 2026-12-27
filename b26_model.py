"""Ordered counterfactual rescue and equivariant permutation memory correction."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b20_net import IND
from b25_model import prefix,SEEDS
from b26_bank import ROOT,TRAIN,R


def load(s,r):
    folder = ROOT.parent/'b25' if s in TRAIN else ROOT
    with np.load(folder/f'cache{s}_{r}.npz') as f:
        return {k:torch.from_numpy(f[k]) for k in f.files}


def labels(count):
    fail = count==0
    rescue = fail[:,:,None] & (count[:,None,:]>=3)
    return torch.stack([fail,count/4],-1),rescue


def dataset(s):
    ds = [load(s,r) for r in range(R)]
    d = ds[0]
    y = d['y']
    new = torch.stack([v['out'][:,0] for v in ds],1)
    old = d['pre'][:,0]
    count = (new.argmax(-1)==y[:,None,None]).sum(1)
    return prefix(d),count,old,new,y


def describe(p):
    # For each permutation, marginal evidence for its three implied assignments.
    m = p@IND
    matches = (m[:,None,:]*IND[None]).reshape(-1,6,3,3).sum(-1)
    return torch.cat([p[:,:,None],p.clamp_min(1e-7).log()[:,:,None],
                      matches.sort(-1).values,p.amax(1)[:,None,None].expand(-1,6,1)],-1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(30,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU())
        self.rate = nn.Linear(12,2)
        self.rescue = nn.Sequential(nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
        self.memory = nn.Sequential(nn.Linear(12,16),nn.SiLU(),nn.Linear(16,1))

    def predict(self,x):
        z = self.encoder(x)
        pair = torch.cat([z[:,:,None].expand(-1,-1,4,-1),z[:,None].expand(-1,4,-1,-1)],-1)
        return self.rate(z),self.rescue(pair).squeeze(-1)

    def correct(self,old,new):
        offset = self.memory(torch.cat([describe(old),describe(new)],-1)).squeeze(-1)
        return (new.clamp_min(1e-7).log()+offset).softmax(1)

    def intervene(self,x,a):
        rate,pair = [v.sigmoid() for v in self.predict(x)]
        i = torch.arange(len(a))
        net = (pair-pair.transpose(1,2))[i,a]
        safe = rate[:,:,1]>=rate[i,a,1,None]-.02
        best,b = net.masked_fill(~safe,-1).max(1)
        switch = (rate[i,a,0]>=.25)&(best>.02)
        return torch.where(switch,b,a),rate,pair


def train():
    x,count,old,new,y = [torch.cat(v) for v in zip(*(dataset(s) for s in TRAIN))]
    target,pairs = labels(count)
    mask = ~torch.eye(4,dtype=torch.bool)
    np.savez(ROOT/'prior.npz',fail=target[:,:,0].mean().item(),rescue=pairs[:,mask].float().mean().item())
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Model()
        opt = torch.optim.AdamW(model.parameters(),lr=.005)
        history = []
        for epoch in range(48):
            epoch_loss = []
            for ix in torch.randperm(len(x)).split(120):
                rate,pair = model.predict(x[ix])
                loss = F.binary_cross_entropy_with_logits(rate,target[ix])
                loss += F.binary_cross_entropy_with_logits(pair[:,mask],pairs[ix][:,mask].float())
                j = torch.randint(len(x),(512,))
                post = new[j,torch.randint(R,(512,)),torch.randint(4,(512,))]
                corrected = model.correct(old[j],post)
                loss += F.nll_loss(corrected.clamp_min(1e-8).log(),y[j])
                opt.zero_grad()
                loss.backward()
                opt.step()
                epoch_loss.append(loss.item())
            history.append(np.mean(epoch_loss))
        np.savez(ROOT/f'model{seed}.npz',history=history,**{k:v.numpy() for k,v in model.state_dict().items()})
        print(seed,history[-1],sum(p.numel() for p in model.parameters()),flush=True)


def restore(seed):
    model = Model()
    with np.load(ROOT/f'model{seed}.npz') as f:
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
    return model.eval()


if __name__=='__main__':
    train()
