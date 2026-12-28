"""Shared reliability score with bounded log-odds correction and label-free causal traces."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b445_filter import prepare, soft, mix, expert, weights, traditional
from b445_dev import OUT, load

RUNS = dict(memory=445,again=1445,third=2445,memoryless=445,no_dp=445,
            unlimited=445,linear_trace=445)


class Reliability(nn.Module):
    def __init__(self,d,linear=False):
        super().__init__()
        self.body = nn.Linear(d,1,bias=False) if linear else nn.Sequential(
            nn.Linear(d,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))

    def forward(self,x):
        return self.body(x).squeeze(-1)


def limit(s,meta):
    b = meta['bound']
    return s if b is None else b*torch.tanh(s/b)


def group_weights(r):
    g = r['group']
    counts = np.bincount(g)
    return np.broadcast_to(len(g)/(len(counts)*counts[g])[:,None],r['y'].shape)


def scale(x,m):
    mu = np.array(m['mean'],dtype='f')
    sd = np.array(m['std'],dtype='f')
    return torch.from_numpy(((x-mu)/sd).clip(-5,5))


def validation(score,r):
    g = r['group']
    y = r['y']
    valid = r['valid']
    bad = (score.argmax(-1)!=y)|~valid
    ce = -np.log(np.take_along_axis(score,y[...,None],-1)[...,0].clip(min=1.e-20))*valid
    rate = [float(bad[g==j].mean()) for j in range(16)]
    avg = float(np.mean(rate))
    nll = float(np.mean(ce*group_weights(r)))
    return [avg+.10*nll,avg,nll,int(bad.sum()),rate]


def train(name,fit,val):
    seed = RUNS[name]
    torch.manual_seed(seed)
    x,w,p = prepare(fit,name)
    k,d = x.shape[-2:]
    rows = x.reshape(-1,k,d)
    meta = dict(seed=seed,name=name,mean=rows.mean((0,1)).tolist(),
                std=rows.std((0,1)).clip(min=.12).tolist(),bound=None if name=='unlimited' else 1.75)
    z = scale(rows,meta)
    del rows,x
    n = len(z)
    y = fit['y'].ravel()
    target = p.reshape(n,6,k)[np.arange(n),y]
    lp = torch.tensor(np.log(target.clip(min=1.e-35)),dtype=torch.float32)
    given = torch.tensor(w.reshape(n,k),dtype=torch.float32)
    mass = torch.tensor((group_weights(fit)*fit['valid']).ravel(),dtype=torch.float32)
    x2,w2,p2 = prepare(val,name)
    v = scale(x2,meta)
    net = Reliability(d,name=='linear_trace')
    opt = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.04)
    best,history = None,[]
    for ep in range(1,33):
        net.train()
        for idx in torch.randperm(n).split(640):
            extra = limit(net(z[idx]),meta)
            logw = F.log_softmax(given[idx]+extra,dim=-1)
            loss = -torch.logsumexp(lp[idx]+logw,dim=-1)
            final = (mass[idx]*(loss+.0006*extra.square().mean(-1))).mean()
            opt.zero_grad(set_to_none=True)
            final.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
        if ep%4:
            continue
        net.eval()
        with torch.no_grad():
            score = mix(p2,soft(w2+limit(net(v),meta).numpy()))
        terms = validation(score,val)
        item = [*terms[:4],ep,terms[-1]]
        history.append(item)
        if best is None or item<best:
            best = item
            state = {k:v.detach().clone() for k,v in net.state_dict().items()}
    meta.update(history=history,selected=best,parameters=sum(o.numel() for o in net.parameters()))
    torch.save(state,OUT/(name+'.pt'))
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    print(name,best[:5],flush=True)


def restore(name):
    m = json.loads((OUT/(name+'.json')).read_text())
    net = Reliability(len(m['mean']),name=='linear_trace')
    net.load_state_dict(torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True))
    return m,net.eval()


@torch.no_grad()
def predict(row,meta,net,reset=False):
    x,base,p = prepare(row,meta['name'],reset)
    u = limit(net(scale(x,meta)),meta).numpy()
    w = soft(base+u)
    return mix(p,w),w


def tune(score,r):
    z = np.log(score.clip(min=1.e-35))
    result = []
    for t in np.geomspace(.5,4.,49):
        p = soft(z/t)
        ce = -np.log(np.take_along_axis(p,r['y'][...,None],-1)[...,0].clip(min=1.e-20))
        result.append([float(np.mean(ce*r['valid']*group_weights(r))),float(t)])
    return min(result)


def geometry(fit,val):
    out = {}
    for label,r in [('fit',fit),('val',val)]:
        prob,support = expert(r['logit'])
        choices = traditional(r)
        base = mix(prob,np.exp(weights(support,prob.shape[-1])))
        choices['prior_pool'] = base.argmax(2)
        rank = []
        for key,pred in choices.items():
            bad = (pred!=r['y'])|~r['valid']
            rank.append([float((bad*group_weights(r)).mean()),int(bad.sum()),key])
        out[label] = sorted(rank)
        print(label,out[label][:3],flush=True)
    (OUT/'traditional.json').write_text(json.dumps(out,indent=2)+'\n')


def main():
    torch.set_num_threads(2)
    fit,val = load('fit'),load('val')
    geometry(fit,val)
    for k in RUNS:
        train(k,fit,val)
    cal = load('cal')
    score,w = predict(cal,*restore('memory'))
    p,support = expert(cal['logit'])
    geo = mix(p,np.exp(weights(support,p.shape[-1])))
    check = dict(temperature=tune(score,cal),physical_temperature=tune(geo,cal))
    (OUT/'calibration.json').write_text(json.dumps(check,indent=2)+'\n')


if __name__=='__main__':
    main()
