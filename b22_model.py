"""Causal retain/update scores and adaptive flash spending."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b22_obs import ROOT,labels
from b213 import B

SEEDS = (22,23,24)


def paths(s):
    with np.load(ROOT/f'paths{s}.npz') as f:
        return {k:torch.from_numpy(f[k]) for k in f.files}


class Risk(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(14,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))

    def forward(self,d):
        # Each hypothesis uses only the prefix of score history that has arrived.
        hist = []
        out = []
        for j,z in enumerate(d['scores'].unbind(1)):
            rank = z.sort(1,descending=True).values
            gap = z-rank[:,:1]
            hist.append(gap)
            h = torch.stack(hist,1)
            common = torch.cat([rank[:,:2],rank[:,:1]-rank[:,1:3],d['ctx'],
                                d['saturation'][:,j:j+1],torch.full_like(rank[:,:1],j/2)],1)
            f = torch.stack([gap,h.mean(1),h.amin(1),h.amax(1),
                             (h==0).float().mean(1),h[:,0]],2)
            out.append(self.net(torch.cat([common[:,None].expand(-1,6,-1),f],2)).squeeze(-1))
        return torch.stack(out,1)


def fit():
    data = paths(240000)
    y = torch.from_numpy(labels(240000)[0])
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Risk()
        opt = torch.optim.AdamW(model.parameters(),lr=.008)
        hist = []
        for epoch in range(60):
            losses = []
            for ix in torch.randperm(len(y)).split(90):
                logits = model({k:v[ix] for k,v in data.items()})
                loss = F.cross_entropy(logits.flatten(0,1),y[ix,None].expand(-1,3).reshape(-1))
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            hist.append(np.mean(losses))
        np.savez(ROOT/f'risk{seed}.npz',history=hist,**{k:v.numpy() for k,v in model.state_dict().items()})


@torch.no_grad()
def posterior(data,seed):
    net = Risk()
    with np.load(ROOT/f'risk{seed}.npz') as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
    return net.eval()(data).softmax(-1).numpy()


def allocate(conf,policy):
    # Maintain reachability of exactly B flashes with at most two per unit.
    counts = np.zeros(len(conf),int)
    forced = np.zeros(len(conf),int)
    for i in range(len(conf)):
        if i%B==0:
            left = B
        remain = B-i%B
        minimum = max(0,left-2*(remain-1))
        maximum = min(2,left)
        for stage in (0,1):
            if stage>=maximum:
                break
            if stage<minimum:
                forced[i] += 1
            else:
                low,high,again,feedback = policy
                slack = left/remain-1
                current = conf[i,stage]
                # Discard hopeless cases. Commit easy ones without another exposure.
                if current<low-feedback*slack or current>=(again if stage else high)+feedback*slack:
                    break
            counts[i] += 1
        left -= counts[i]
        if remain==1:
            assert left==0
    return counts,forced


if __name__=='__main__':
    fit()
