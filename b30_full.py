"""Exploratory raw sensor ablation: no warp, pooling or downsampling before MLP."""
import numpy as np
import torch
from torch import nn
from b30_probe import TRAIN,DEV,TEST,ROOT,SEEDS,criterion


def sensor(splits,mask=None):
    rows = []
    for s in splits:
        with np.load(ROOT/f'frames{s}.npz') as f:
            x = f['frames'].reshape(600,-1)
        if mask is None:
            # Only eliminate exactly constant background coordinates from the first training bank.
            mask = np.flatnonzero(x.max(0)!=x.min(0))
            bg = x[0].copy()
            bg[mask] = 0
            np.savez_compressed(ROOT/'mask.npz',mask=mask,background=bg)
        with np.load(ROOT/'mask.npz') as f:
            bg = f['background']
        z = x[:,mask]
        x[:,mask] = 0
        assert (x==bg).all()
        rows.append(z)
    return torch.from_numpy(np.concatenate(rows)),mask


def train():
    torch.set_num_threads(3)
    x,mask = sensor(TRAIN)
    v,_ = sensor(DEV,mask)
    t,_ = sensor(TEST,mask)
    y = torch.from_numpy(np.load(ROOT/'work_train.npz')['gain'])
    vy = torch.from_numpy(np.load(ROOT/'work_dev.npz')['gain'])
    mu = x.float().mean(0)
    sigma = x.float().std(0).clamp_min(1.)
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(len(mask),64),nn.SiLU(),nn.Dropout(.15),
                            nn.Linear(64,32),nn.SiLU(),nn.Linear(32,4))
        opt = torch.optim.AdamW(net.parameters(),lr=.0004)
        best = float('inf')
        log = []
        for epoch in range(16):
            net.train()
            for ix in torch.randperm(len(x)).split(180):
                loss = criterion(net((x[ix].float()-mu)/sigma)-y[ix])
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val = criterion(net((v.float()-mu)/sigma)-vy).item()
                log.append(val)
                if val<best:
                    best = val
                    saved = {k:w.clone() for k,w in net.state_dict().items()}
        net.load_state_dict(saved)
        with torch.no_grad():
            pred = net((t.float()-mu)/sigma).numpy()
        np.savez_compressed(ROOT/f'full{seed}.npz',history=log,pred=pred,mu=mu.numpy(),sigma=sigma.numpy(),
                            params=sum(v.numel() for v in net.parameters()),**{k:v.numpy() for k,v in saved.items()})
        print(seed,len(mask),best,flush=True)


if __name__=='__main__':
    train()
