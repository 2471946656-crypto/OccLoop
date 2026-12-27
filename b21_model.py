"""Choose a single exit light from the first six frames. No metadata input."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b20_net import PERM
from b203 import trained,forward,margin,control
from b21_scene import ROOT

SEEDS = (21,22,23)


def load(s):
    with np.load(ROOT/f'{s}.npz') as f:
        x = torch.from_numpy(f['patches']).float().mean(-1)/255
        y = torch.tensor((f['perm'][:,None]==PERM).all(-1).argmax(-1))
        return x,y,torch.from_numpy(f['twins'])


def observed(bank,action):
    idx = torch.arange(len(bank))
    entry = torch.cat([bank[:,0],bank[:,1]],2)
    return torch.stack([entry,torch.cat([bank[:,2],bank[idx,3+action]],2)],1)


def features(prefix):
    assert prefix.shape[1]==3
    # Brightness/saturation distribution per station and view; no future flash.
    return torch.cat([v.flatten(1) for v in (prefix.mean((-1,-2)),prefix.std((-1,-2)),
                     (prefix>.94).float().mean((-1,-2)))],1)


def post(scores):
    z = scores.sort(1,descending=True).values
    return torch.cat([z,z[:,:1]-z[:,1:],z.std(1,keepdim=True)],1)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.pick = nn.Sequential(nn.Linear(54,24),nn.SiLU(),nn.Linear(24,4))
        self.risk = nn.Sequential(nn.Linear(12,16),nn.SiLU(),nn.Linear(16,2))

    def choose(self,prefix):
        return self.pick(features(prefix)).argmax(1)

    def judge(self,scores):
        ok,distinct = self.risk(post(scores)).sigmoid().unbind(1)
        return ok,distinct


@torch.no_grad()
def outcomes(x):
    # Offline counterfactual training only.
    model = trained(20)
    scores = []
    for a in range(4):
        obs = observed(x,torch.full((len(x),),a))
        scores.append(forward(model,obs)[0])
    return torch.stack(scores,1)


def fit():
    x,y,twins = load(230000)
    all_scores = outcomes(x)
    reward = (all_scores.argmax(-1)==y[:,None]).float()
    np.savez_compressed(ROOT/'train_scores.npz',scores=all_scores.numpy())
    f = features(x[:,:3])
    g = post(all_scores.flatten(0,1)).view(len(x),4,-1)
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Head()
        opt = torch.optim.AdamW(net.parameters(),lr=.012)
        history = []
        for epoch in range(75):
            log = []
            for idx in torch.randperm(len(x)).split(100):
                acts = net.pick(f[idx])
                ok,distinct = net.risk(g[idx]).unbind(-1)
                # Twins supply no identifiable best action.
                valid = ~twins[idx]
                pick_loss = F.binary_cross_entropy_with_logits(acts[valid],reward[idx][valid])
                classify = F.binary_cross_entropy_with_logits(ok,reward[idx])
                detect = F.binary_cross_entropy_with_logits(distinct,valid[:,None].expand_as(ok).float())
                loss = pick_loss+classify+detect
                opt.zero_grad()
                loss.backward()
                opt.step()
                log.append(loss.item())
            history.append(np.mean(log))
        np.savez(ROOT/f'head{seed}.npz',history=history,**{k:v.numpy() for k,v in net.state_dict().items()})
        print(seed,history[-1],flush=True)


def restore(seed):
    model = Head()
    with np.load(ROOT/f'head{seed}.npz') as f:
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
    return model.eval()


if __name__=='__main__':
    fit()
