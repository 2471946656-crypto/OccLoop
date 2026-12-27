"""B21.2: shared directional utility and within-fixture ambiguity calibration."""
import json
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from b21_model import SEEDS,ROOT,load,restore,trained,observed,post,forward,margin,outcomes
from b21_tune import heuristic,confidence,quality,deploy_cut
from b21_eval import report
from b203 import control


def cues(prefix):
    assert prefix.shape[1]==3
    # Reflect station order relative to candidate side. Share weights for left and right.
    parts = []
    for j in range(4):
        p = prefix[:,:,::1] if j%2==0 else prefix.flip(2)[:,[1,0,2]]
        q = p.mean((-2,-1))
        sat = (p>.91).float().mean((-2,-1))
        fields = []
        for z in [q,sat]:
            fields.extend([z.mean(2),z[:,:,0]-z[:,:,2]])
        flat = torch.cat([a.flatten(1) for a in fields],1)
        parts.append(torch.cat([flat,torch.full_like(flat[:,:1],float(j>=2))],1))
    return torch.stack(parts,1)


def within(prefix):
    # Each endpoint separately versus itself. A small alternative-permutation gap
    # indicates look-alike parts even before cross-endpoint association.
    entry = torch.cat([prefix[:,0],prefix[:,1]],2)
    probe = prefix[:,2]
    pairs = [torch.stack([t,t],1) for t in (entry,probe)]
    return torch.stack([margin(control(p,'weighted','sym',2)) for p in pairs],1)


class Direction(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Sequential(nn.Linear(25,24),nn.SiLU(),nn.Linear(24,1))
        self.judge = nn.Sequential(nn.Linear(14,16),nn.SiLU(),nn.Linear(16,2))

    def choose(self,prefix):
        return self.value(cues(prefix)).squeeze(-1).argmax(1)

    def assess(self,z,context):
        return self.judge(torch.cat([post(z),context],1)).sigmoid().unbind(1)


def fit():
    x,y,twin = load(230000)
    f = cues(x[:,:3])
    ctx = within(x[:,:3])
    z = torch.from_numpy(np.load(ROOT/'train_scores.npz')['scores'])
    ok = (z.argmax(-1)==y[:,None]).float()
    true = F.one_hot(y,6).bool()[:,None]
    gap = (z*true).sum(-1)-z.masked_fill(true,-100).amax(-1)
    advantage = gap-gap.mean(1,keepdim=True)
    obs = torch.cat([post(z.flatten(0,1)).reshape(len(x),4,-1),ctx[:,None].expand(-1,4,-1)],2)
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Direction()
        opt = torch.optim.AdamW(model.parameters(),lr=.012)
        log = []
        for epoch in range(90):
            loss_epoch = []
            for idx in torch.randperm(len(x)).split(100):
                valid = ~twin[idx]
                value = model.value(f[idx]).squeeze(-1)
                pred = value-value.mean(1,keepdim=True)
                utility = F.smooth_l1_loss(pred[valid],advantage[idx][valid]*6)
                hit,dist = model.judge(obs[idx]).unbind(-1)
                loss = utility+F.binary_cross_entropy_with_logits(hit,ok[idx])
                loss += F.binary_cross_entropy_with_logits(dist,valid[:,None].expand_as(hit).float())
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_epoch.append(loss.item())
            log.append(np.mean(loss_epoch))
        np.savez(ROOT/f'direction{seed}.npz',history=log,**{k:v.numpy() for k,v in model.state_dict().items()})


def get(seed):
    model = Direction()
    with np.load(ROOT/f'direction{seed}.npz') as f:
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
    return model.eval()


def adjusted(c,ctx,w):
    return c+w*ctx[:,0]


@torch.no_grad()
def predict(x,cfg):
    prefix = x[:,:3]
    ctx = within(prefix)
    base = json.loads((ROOT/'config.json').read_text())
    c = base['rule']
    a = heuristic(prefix,c['action'])
    z = control(observed(x,a),*c['matcher'])
    raw = confidence(z,c['rank'])
    adj = adjusted(raw,ctx,cfg['weight'])
    out = dict(rule=(a,z,raw,raw,c['cut']),enhanced=(a,z,adj,adj,cfg['enhanced']))
    mem = trained(20)
    cache = {}
    for seed in SEEDS:
        k = str(seed)
        net = get(seed)
        for name in ['direction','expert','fixed']:
            if name=='direction':
                a = net.choose(prefix)
            else:
                a = heuristic(prefix,base[k][name]['action'])
            token = a.numpy().tobytes()
            if token not in cache:
                cache[token] = forward(mem,observed(x,a))[0]
            z = cache[token]
            conf,ident = net.assess(z,ctx)
            out[name+k] = (a,z,conf,ident,cfg.get(name+k,0))
            if name=='direction':
                out['margin'+k] = (a,z,margin(z),margin(z),cfg.get('margin'+k,0))
                old,oldid = restore(seed).judge(z)
                out['old'+k] = (a,z,old,oldid,cfg.get('old'+k,0))
    return out


@torch.no_grad()
def tune():
    x,y,_ = load(231000)
    cfg = {'weight':0,'enhanced':0}
    rec = predict(x,cfg)
    ctx = within(x[:,:3])
    a,z,raw,_,_ = rec['rule']
    w = max([0,.01,.03,.06,.1,.2,.4,.8,1.6],key=lambda v:quality(z,adjusted(raw,ctx,v),y))
    cfg['weight'] = w
    cfg['enhanced'] = deploy_cut(adjusted(raw,ctx,w))
    for k,(_,scores,conf,_,_) in rec.items():
        if k not in ['rule','enhanced']:
            cfg[k] = deploy_cut(conf)
        if k.endswith('21') or k=='rule':
            print(k,quality(scores,conf,y),flush=True)
    (ROOT/'tuning.json').write_text(json.dumps(cfg,indent=2)+'\n')


def run(s):
    x,y,twins = load(s)
    cfg = json.loads((ROOT/'tuning.json').read_text())
    report(s,predict(x,cfg),y,twins,'direction',('enhanced','rule','fixed','expert','margin','old'),'next')


if __name__=='__main__':
    fit()
    tune()
    for s in (234000,235000,236000):
        run(s)
