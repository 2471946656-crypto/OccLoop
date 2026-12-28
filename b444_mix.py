"""Reliability of physics explanations. Positive arithmetic pooling cannot overturn unanimity."""
import json
import numpy as np
import torch
from torch import nn
from b444_physics import NAMES,BANK,PAIR,DP,OUT

RUNS = dict(gate=444,seed2=1444,seed3=2444,no_dp=444,no_lane=444,
            no_evidence=444,linear_gate=444)


def logsum(x,axis,keep=False):
    a = x.max(axis,keepdims=True)
    out = a+np.log(np.exp(x-a).sum(axis,keepdims=True))
    return out if keep else np.squeeze(out,axis)


def logprob(z,axis=1):
    return z-logsum(z,axis,True)


def components(name):
    blocked = DP if name=='no_dp' else PAIR if name=='no_lane' else ()
    return [k for k in NAMES if k not in blocked]


def representation(logit,cfg):
    """One vector per scene, invariant to renaming the six exit classes."""
    cols = cfg['components']
    idx = [NAMES.index(k) for k in cols]
    n = sum(k in BANK for k in cols)
    z = logit[:,:,idx]
    lp = logprob(z/np.array(cfg['T'])[None,None])
    prob = np.exp(lp)
    # Density terms are comparable only for the generative group.
    likelihood = logsum(z[:,:,:n],1)
    evidence = logprob(likelihood)
    if cfg['variant']=='no_evidence':
        evidence = np.full_like(evidence,-np.log(n))
    prior = np.column_stack([np.log(.75)+evidence,np.full((len(z),len(cols)-n),np.log(.25/(len(cols)-n)))])
    order = np.sort(lp,axis=1)
    margin = order[:,-1]-order[:,-2]
    entropy = -(prob*lp).sum(1)
    agreement = np.matmul(prob.transpose(0,2,1),prob)
    i,j = np.triu_indices(len(cols),1)
    x = np.column_stack([np.log1p(margin).clip(0.,6.),entropy,prob.max(1),
                         evidence.clip(-12,0),agreement[:,i,j]])
    return x,prior,lp


def combine(log_w,lp):
    return logsum(logprob(log_w)[:,None,:]+lp,2)


def features(row,meta):
    x,prior,lp = representation(row['logit'],meta)
    x = ((x-np.array(meta['mean']))/np.array(meta['sd'])).clip(-4,4)
    return torch.tensor(x,dtype=torch.float32),prior,lp


class Gate(nn.Module):
    def __init__(self,n,k,linear=False):
        super().__init__()
        if linear:
            self.body = nn.Linear(n,k)
        else:
            self.body = nn.Sequential(nn.Linear(n,28),nn.SiLU(),nn.Linear(28,16),nn.SiLU(),nn.Linear(16,k))

    def forward(self,x):
        return self.body(x)


@torch.no_grad()
def predict(row,net,meta):
    x,prior,lp = features(row,meta)
    log_w = prior+net(x).numpy()
    return combine(log_w,lp),np.exp(logprob(log_w))


def restore(name):
    meta = json.loads((OUT/(name+'.json')).read_text())
    net = Gate(len(meta['mean']),len(meta['components']),name=='linear_gate')
    net.load_state_dict(torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True))
    return net.eval(),meta


def baselines(row,cfg):
    z = row['logit']
    _,prior,lp = representation(z,cfg)
    mean = np.zeros_like(prior)
    fixed = mean+np.log(np.array(cfg['fixed']).clip(1.e-50))
    # Handcrafted integrated density mixture, no class-temperature calibration.
    raw = logprob(logsum(z[:,:,:len(BANK)],2))
    density = logprob(logsum(prior[:,None,:len(BANK)]+lp[:,:,:len(BANK)],2))
    return dict(uniform=combine(mean,lp),fixed=combine(fixed,lp),density=raw,scaled_density=density,
                prior_pool=combine(prior,lp),initial=lp[:,:,cfg['anchor_index']])
