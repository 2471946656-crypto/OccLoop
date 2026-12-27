"""Estimate paired transitions before acquiring the candidate flash."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b23_cache import labels,ROOT,TRAIN,DEV,TEST

SEEDS = (23,24,25)


def data(splits):
    items = []
    for s in splits:
        with np.load(ROOT/f'cache{s}.npz') as f:
            items.append({k:torch.from_numpy(f[k]) for k in f.files})
    return {k:torch.cat([v[k] for v in items]) for k in items[0]}


def truth(splits):
    return [torch.from_numpy(np.concatenate(v)) for v in zip(*(labels(s) for s in splits))]


def features(d,j):
    # No out, no unacquired image, no simulator identity or lighting parameters.
    p = d['pre'][:,j]
    rank = p.sort(1,descending=True).values
    q = d['prefix']
    more = d['extra'] if j else torch.zeros_like(q)
    obs = [q,more]
    if j:
        diff = torch.arange(4)[None,:]^d['action'][:,0:1]
        relation = F.one_hot(diff,4).float()
        same = (p.argmax(1)==d['pre'][:,0].argmax(1)).float()
    else:
        relation = torch.zeros(len(p),4,4)
        same = torch.zeros(len(p))
    common = torch.cat([rank[:,:3],d['ctx'],same[:,None],torch.full_like(rank[:,:1],j)],1)
    return torch.cat(obs+[relation,common[:,None].expand(-1,4,-1)],2)


def targets(d,y,twins,j):
    pre = d['pre'][:,j].argmax(1)==y
    valid = d['out'][:,j].sum(-1)>0
    after = (d['out'][:,j].argmax(2)==y[:,None])&valid
    code = 2*pre[:,None].long()+after.long()
    recoverable = after.any(1)&~twins
    return code,valid,pre,recoverable


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(61,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU())
        self.transition = nn.Linear(16,4)
        self.possible = nn.Linear(16,1)

    def forward(self,x):
        z = self.body(x)
        return self.transition(z),self.possible(z.mean(1)).flatten()


def fit():
    d = data(TRAIN)
    y,t = truth(TRAIN)
    x = torch.cat([features(d,j) for j in range(2)])
    code,valid,pre,possible = [torch.cat(v) for v in zip(*(targets(d,y,t,j) for j in range(2)))]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Value()
        opt = torch.optim.AdamW(net.parameters(),lr=.006)
        log = []
        for epoch in range(36):
            batch = []
            for ix in torch.randperm(len(x)).split(180):
                a,b = net(x[ix])
                mask = valid[ix]
                loss = F.cross_entropy(a[mask],code[ix][mask])
                loss += .4*F.binary_cross_entropy_with_logits(b,possible[ix].float())
                opt.zero_grad()
                loss.backward()
                opt.step()
                batch.append(loss.item())
            log.append(np.mean(batch))
        np.savez(ROOT/f'value{seed}.npz',history=log,**{k:v.numpy() for k,v in net.state_dict().items()})
        print(seed,log[-1],flush=True)


def restore(seed):
    net = Value()
    with np.load(ROOT/f'value{seed}.npz') as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
    return net.eval()


@torch.no_grad()
def estimate(net,d,j):
    raw,possible = net(features(d,j))
    prob = raw.softmax(-1)
    gain = prob[:,:,1]-prob[:,:,2]
    if j:
        gain.scatter_(1,d['action'][:,:1],-10.)
    return prob,possible.sigmoid(),gain


if __name__=='__main__':
    fit()
