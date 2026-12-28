"""Held-out diagnostic regressors. Never train on B30 actions or images."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from b25_model import prefix
from b30_bank import ROOT,TEST,R

TRAIN = tuple(range(280000,283000,1000))+tuple(range(290000,293000,1000))+tuple(range(300000,303000,1000))
DEV = (310000,311000,312000)
METHODS = ('small','wide','pixels','cnn','fusion','hidden')
SEEDS = (30,31)


def read(s):
    folder = Path('b'+str(s//10000-2))
    with np.load(folder/f'patch{s}_0.npz') as f:
        rgb = torch.from_numpy(f['patch'][:,:3].copy()).permute(0,1,2,3,6,4,5).reshape(-1,54,12,12)
        env = torch.from_numpy(f['env']).float()
    if s in TEST:
        with np.load(ROOT/f'cache{s}.npz') as f:
            d = {k:torch.from_numpy(f[k]) for k in ('pre','ctx','prefix','y')}
            out = torch.from_numpy(f['out'][:,:,:4])
    else:
        rows = []
        for r in range(R):
            with np.load(folder/f'cache{s}_{r}.npz') as f:
                if not r:
                    d = {k:torch.from_numpy(f[k]) for k in ('pre','ctx','prefix','y')}
                rows.append(torch.from_numpy(f['out'][:,0]))
        out = torch.stack(rows)
    y = d['y']
    before = d['pre'][:,0].argmax(1)==y
    rate = (out.argmax(-1)==y[None,:,None]).float().mean(0)
    return prefix(d).flatten(1),rgb,env,rate-before[:,None].float()


def prepare():
    for name,splits in [('train',TRAIN),('dev',DEV),('test',TEST)]:
        vals = [torch.cat(t).numpy() for t in zip(*(read(s) for s in splits))]
        np.savez(ROOT/f'work_{name}.npz',**dict(zip(('comp','rgb','env','gain'),vals)))


class Probe(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.k = k
        dim = dict(small=120,wide=120,pixels=7776,cnn=96,fusion=216,hidden=154)[k]
        width = 24 if k=='small' else 64 if k=='pixels' else 128
        if k in ('cnn','fusion'):
            self.encoder = nn.Sequential(nn.Conv2d(54,24,3,padding=1),nn.BatchNorm2d(24),nn.SiLU(),
                                         nn.Conv2d(24,32,3,stride=2,padding=1),nn.BatchNorm2d(32),nn.SiLU(),
                                         nn.Conv2d(32,48,3,stride=2,padding=1),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(dim,width),nn.SiLU(),nn.Dropout(.15),
                                  nn.Linear(width,width//2),nn.SiLU(),nn.Linear(width//2,4))

    def forward(self,x):
        if self.k in ('cnn','fusion'):
            z = self.encoder(x[0])
            x = [z.mean((2,3)),z.amax((2,3)),*x[1:]]
        return self.head(torch.cat(x,1))


def centered(x):
    return x-x.mean(1,keepdim=True)


def criterion(error):
    return centered(error).square().mean()+.1*error.square().mean()


def arrays(k):
    keys = dict(small=['comp'],wide=['comp'],hidden=['comp','env'],pixels=['rgb'],
                cnn=['rgb'],fusion=['rgb','comp'])[k]
    result = []
    norm = {}
    for split in ('train','dev','test'):
        x = []
        with np.load(ROOT/f'work_{split}.npz') as f:
            for key in keys:
                v = torch.from_numpy(f[key]).float()
                if split=='train':
                    dims = (0,2,3) if key=='rgb' else (0,)
                    norm[key] = (v.mean(dims,keepdim=True),v.std(dims,keepdim=True).clamp_min(1e-5))
                mu,sigma = norm[key]
                z = (v-mu)/sigma
                x.append(z.flatten(1) if k=='pixels' else z)
            result.append((x,torch.from_numpy(f['gain'])))
    return result


def train(k):
    torch.set_num_threads(2)
    (x,y),(vx,vy),(tx,_) = arrays(k)
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Probe(k)
        opt = torch.optim.AdamW(net.parameters(),lr=.0004 if k=='pixels' else .002)
        history = []
        best = float('inf')
        for epoch in range(16):
            net.train()
            for ix in torch.randperm(len(y)).split(180):
                loss = criterion(net([v[ix] for v in x])-y[ix])
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                pred = torch.cat([net([v[ix] for v in vx]) for ix in torch.arange(len(vy)).split(180)])
                score = criterion(pred-vy).item()
                history.append(score)
                if score<best:
                    best = score
                    saved = {name:t.clone() for name,t in net.state_dict().items()}
        net.load_state_dict(saved)
        with torch.no_grad():
            pred = torch.cat([net([v[ix] for v in tx]) for ix in torch.arange(len(tx[0])).split(180)])
        np.savez_compressed(ROOT/f'{k}{seed}.npz',history=history,pred=pred.numpy(),
                            params=sum(t.numel() for t in net.parameters()),**{k:v.numpy() for k,v in saved.items()})
        print(k,seed,np.argmin(history)+1,best,flush=True)


if __name__=='__main__':
    prepare()
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(train,('cnn','fusion','small','wide','hidden','pixels')))
