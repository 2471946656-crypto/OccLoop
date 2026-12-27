"""Paired rerender training and causal Bayesian/GRU fusion. No target labels online."""
import csv
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b19_net import ROOT,T,SEEDS,labels,load,votes,restore,evidence,chroma,mlp
from b19_eval import bayes,score,interval,traditional,association


def paired(start):
    p,q = load(start),load(f'{start}_aug')
    for i in [1,2]:
        np.testing.assert_array_equal(p[i],q[i])
    return [np.concatenate(pair) for pair in zip(p,q)]


def prior(h):
    return bayes(h,*json_cfg()[1])


def json_cfg():
    return json.loads((ROOT/'config.json').read_text())['rule']


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.blend = mlp(4)
        self.accept = mlp(9)
        self.encode = nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,10))
        self.link = mlp(10)

    def forward(self,x,r,b,h):
        peak = h.amax(-1)
        features = torch.stack([(r-38)/10,(b-38)/10,(r-b).abs()/4,peak/3],-1)
        mix = self.blend(features).squeeze(-1).sigmoid()
        angle = b+mix*(r-b)
        e,_ = evidence(x,angle)
        t = x[:,:,0]
        area = t[...,5:6].clamp_min(1).log()
        coverage = (e[...,2:3]+.04)/(e[...,3:4]+.04)
        gate = self.accept(torch.cat([e,coverage.log(),t[...,9:10]],-1)).squeeze(-1)
        rgb = t[...,2:5]
        hue = chroma(rgb-rgb.amin(-1,keepdim=True))
        # Remove common intensity changes and retain response to shape.
        z = self.encode(torch.cat([chroma(rgb)*2,hue,area,t[...,6:9]],-1))
        sim = self.link((z[:,0,:,None]-z[:,1,None,:]).abs()*4).squeeze(-1)
        return angle,gate,sim,z


def fit(seed,penalty=True):
    torch.manual_seed(seed)
    x,y,a = paired(200000)
    n = len(x)//2
    ids = labels(x,y)
    t = torch.from_numpy(x)
    h = votes(t)
    b = prior(h)
    r = restore(seed).estimate(h).detach()
    truth = torch.tensor(a[:,None],dtype=torch.float32)
    model = Fusion()
    opt = torch.optim.AdamW(model.parameters(),lr=.007)
    hist = []
    for epoch in range(24):
        logs = []
        for ix in torch.randperm(n).split(160):
            j = torch.cat([ix,ix+n])
            v,p = t[j],ids[j]
            theta,g,s,z = model(v,r[j],b[j],h[j])
            valid = v[:,:,0,:,5]>0
            ok = p>=0
            links = (p[:,0,:,None]==p[:,1,None,:])
            mask = ok[:,0,:,None]&ok[:,1,None,:]
            cal = F.smooth_l1_loss(theta,truth[j].expand_as(theta))
            det = F.binary_cross_entropy_with_logits(g[valid],ok[valid].float())
            link = F.binary_cross_entropy_with_logits(s[mask],links[mask].float())
            # Same underlying object in paired source renders, not same proposal rank.
            left,right = z.chunk(2)
            u,w = p.chunk(2)
            i,time,k,l = torch.where((u[...,None]==w[:,:,None,:])&(u[...,None]>=0))
            consist = (left[i,time,k]-right[i,time,l]).abs().mean()
            loss = .25*cal+det+link+(.5*consist if penalty else 0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            logs.append([cal.item(),det.item(),link.item(),consist.item()])
        hist.append(np.mean(logs,0))
    name = 'fuse' if penalty else 'free'
    np.savez(ROOT/f'{name}{seed}.npz',history=hist,**{k:v.numpy() for k,v in model.state_dict().items()})
    print(name,seed,hist[-1],flush=True)


def trained(name,seed):
    net = Fusion()
    with np.load(ROOT/f'{name}{seed}.npz') as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
    return net.eval()


if __name__=='__main__':
    for i in SEEDS:
        fit(i)
        fit(i,False)
