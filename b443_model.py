"""Bound the amount by which learned evidence can overturn the best physical explanation."""
from itertools import product
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from b443_dev import load, leaderboard
from b443_physics import LABELS, ANCHORS, RULES, PHYSICAL, BASE, DPCOLS, OUT, select
from b44_model import posterior

# Keep three representative lateral weights/widths and the classical profiles at the anchor scale.
PHYS_FEAT = [f'{kind}{i}_{j}' for kind in ('integrated','heldout')
             for i,j in [(0,1),(0,3),(1,1),(2,2),(3,1)]]
CHANNELS = [*ANCHORS,*PHYS_FEAT,*[k for k in RULES if k not in ('b42','base')]]
RUNS = dict(capped=443,seed2=1443,seed3=2443,no_hold=443,no_dp=443,unbounded=443,
            naked=443,linear=443)


def inputs(name):
    if name=='no_hold':
        return [k for k in CHANNELS if not k.startswith('heldout')]
    if name=='no_dp':
        return [k for k in CHANNELS if k not in DPCOLS]
    return CHANNELS


def weights(group):
    n = np.bincount(group)
    return len(group)/(len(n)*n[group])


def tune_temp(z,y,weight):
    response = np.arange(len(y))
    choices = []
    for t in np.geomspace(.12,12.,81):
        p = posterior(z,t)
        loss = -(weight*np.log(p[response,y].clip(1e-35))).mean()
        choices.append([float(loss),float(t)])
    return min(choices)[1]


def reference(r):
    ranked = leaderboard(r)
    # Physical anchor and score scale selected only on fitting jobs.
    anchor = ranked[0][2]
    valid = r['valid']
    raw = r['evidence'][valid,:,LABELS.index(anchor)]
    t = tune_temp(-raw,r['truth'][valid],weights(r['group'][valid]))
    return dict(anchor=anchor,temperature=t)


def constants(train,fields):
    valid = train['valid']
    raw = train['evidence'][:,:,select(fields)][valid]
    gap = np.diff(np.sort(raw,axis=1)[:,:2],axis=1)[:,0]
    return np.median(gap,axis=0).clip(min=1e-7).tolist()


def features(cost,meta):
    raw = cost[:,:,select(meta['channels'])]
    s = np.sort(raw,axis=1)[:,:2]
    delta = (raw-s[:,:1])/meta['scale']
    best = (s[:,1:2]-s[:,:1])/meta['scale']
    positive = delta==0.
    margin = np.where(positive,best,-delta)
    x = np.concatenate([positive.astype(float),np.arcsinh(margin).clip(-6,6),
                        margin/(.10+abs(margin)),np.broadcast_to(np.log1p(best).clip(0,6),delta.shape)],2)
    anchor = cost[:,:,LABELS.index(meta['anchor'])]
    prior = (anchor.min(1,keepdims=True)-anchor)/meta['temperature']
    return torch.from_numpy(x.astype('f')),torch.from_numpy(prior.astype('f'))


class Correction(nn.Module):
    def __init__(self,n,linear=False):
        super().__init__()
        self.net = nn.Linear(n,1,bias=False) if linear else nn.Sequential(
            nn.Linear(n,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))

    def forward(self,x):
        return self.net(x).squeeze(-1)


def correct(residual,prior,meta):
    if meta['name']=='naked':
        return residual
    if meta['cap'] is None:
        return prior+residual
    limit = meta['cap']
    return prior+limit*torch.tanh(residual/limit)


def tensor_data(r,meta):
    x,p = features(r['evidence'],meta)
    return (x,p,torch.tensor(r['truth']).long(),torch.tensor(weights(r['group']),dtype=torch.float32),
            torch.tensor(r['valid']))


def selection(z,r):
    bad = (z.argmax(1)!=r['truth'])|~r['valid']
    four = bad.reshape(-1,4).all(1)
    first = bad.reshape(-1,4)[:,0]
    groups = r['group'].reshape(-1,4)[:,0]
    rate = np.stack([[bad[r['group']==g].mean(),four[groups==g].mean(),first[groups==g].mean()]
                     for g in range(8)])
    return [float(rate[:,0].mean()+.25*rate[:,1].mean()),int(bad.sum()),int(four.sum()),
            rate[:,0].tolist()]


def fit(name,train,val,ref):
    seed = RUNS[name]
    torch.manual_seed(seed)
    fields = inputs(name)
    meta = dict(name=name,seed=seed,channels=fields,scale=constants(train,fields),
                cap=None if name in ('unbounded','naked') else 2.,**ref)
    x,p,y,w,ok = tensor_data(train,meta)
    xv,pv,_,_,_ = tensor_data(val,meta)
    net = Correction(x.shape[-1],name=='linear')
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.05)
    best = None
    history = []
    # Weight all eight motion distributions equally. Every update uses independent decisions.
    ids = torch.where(ok)[0]
    for ep in range(1,49):
        net.train()
        for i in ids[torch.randperm(len(ids))].split(384):
            res = net(x[i])
            z = correct(res,p[i],meta)
            loss = (F.cross_entropy(z,y[i],reduction='none')*w[i]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),4.)
            opt.step()
        if ep%4:
            continue
        net.eval()
        with torch.no_grad():
            pred = correct(net(xv),pv,meta).numpy()
        metrics = selection(pred,val)
        entry = [*metrics[:3],ep,metrics[3]]
        history.append(entry)
        if best is None or entry<best:
            best = entry
            state = {k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(state)
    meta.update(selected=best,history=history,parameters=sum(z.numel() for z in net.parameters()))
    return meta,net.eval()


@torch.no_grad()
def apply(net,meta,cost):
    x,p = features(cost,meta)
    r = net(x)
    return correct(r,p,meta).numpy(),p.numpy(),r.numpy()


def restore(name):
    meta = json.loads((OUT/(name+'.json')).read_text())
    net = Correction(4*len(meta['channels']),name=='linear')
    net.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True,map_location='cpu'))
    return meta,net.eval()


def main():
    torch.set_num_threads(2)
    train,val = load('fit'),load('val')
    ref = reference(train)
    assert ref['anchor'] in BASE and ref['anchor'] not in DPCOLS
    print(ref,flush=True)
    for name in RUNS:
        meta,net = fit(name,train,val,ref)
        torch.save(net.state_dict(),OUT/(name+'.pt'))
        print(name,meta['selected'][:4],flush=True)
        (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    del train,val
    cal = load('cal')
    valid = cal['valid']
    y = cal['truth'][valid]
    w = weights(cal['group'][valid])
    meta,net = restore('capped')
    z,p,_ = apply(net,meta,cal['evidence'])
    config = dict(final=tune_temp(z[valid],y,w),initial=tune_temp(p[valid],y,w))
    print(config,flush=True)
    (OUT/'cal.json').write_text(json.dumps(config,indent=2)+'\n')


if __name__=='__main__':
    main()
