"""Controlled change to B23 training: matched direction ranking."""
import numpy as np
import torch
from torch.nn import functional as F
from b23_model import data,truth,features,targets,Value,TRAIN,SEEDS
from b24_bank import ROOT


def ranking(a,code,valid):
    p = a.softmax(-1)
    g = p[:,:,1]-p[:,:,2]
    correct = code%2==1
    pair = (correct&valid)[:,:,None] & (~correct&valid)[:,None,:]
    loss = F.softplus(-5*(g[:,:,None]-g[:,None,:]))
    return (loss*pair).sum()/pair.sum().clamp_min(1)


def train():
    d = data(TRAIN)
    y,t = truth(TRAIN)
    x = torch.cat([features(d,j) for j in range(2)])
    code,valid,_,possible = [torch.cat(v) for v in zip(*(targets(d,y,t,j) for j in range(2)))]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Value()
        opt = torch.optim.AdamW(net.parameters(),lr=.006)
        history = []
        for epoch in range(36):
            batch = []
            for ix in torch.randperm(len(x)).split(180):
                a,b = net(x[ix])
                mask = valid[ix]
                loss = F.cross_entropy(a[mask],code[ix][mask])
                loss += .4*F.binary_cross_entropy_with_logits(b,possible[ix].float())
                loss += .5*ranking(a,code[ix],mask)
                opt.zero_grad()
                loss.backward()
                opt.step()
                batch.append(loss.item())
            history.append(np.mean(batch))
        np.savez(ROOT/f'rank{seed}.npz',history=history,**{k:v.numpy() for k,v in net.state_dict().items()})


def restore(seed):
    net = Value()
    with np.load(ROOT/f'rank{seed}.npz') as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
    return net.eval()


if __name__=='__main__':
    train()
