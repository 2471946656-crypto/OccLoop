"""Cost evidence over permutations and a fallback to the incumbent identity assignment."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from b44_evidence import (RULES,SCALE,GRID,ANISO,method_features,choices,ROOT,load,
                          FITTING,TUNING,CALIBRATING)
from b44_bank import P

NEAR = (P[:,None]!=P[None,:]).sum(2)==2
NBR = np.stack([np.where(row)[0] for row in NEAR])
OPPOSITE = np.stack([np.where(row)[0] for row in (~NEAR)&(~np.eye(6,dtype=bool))])
KINDS = ('full','eight','flat','linear','method')


def representation(score,kind):
    """Axis 1 has six permutations. An expert is an evidence channel, not a class."""
    if kind=='method':
        return method_features(score)
    n = 8 if kind=='eight' else 10
    s = score[:,:,:n]*SCALE[:n]
    order = np.sort(s,axis=1)
    best,runner = order[:,0:1],order[:,1:2]
    delta = s-best
    support = delta<=0
    signed = np.where(support,runner-s,-delta)
    fields = [np.arcsinh(s),np.log1p(delta),np.arcsinh(signed),
              signed/(np.abs(best)+np.abs(signed)+1e-5),support.astype(float),
              (s[:,None,:,:]<s[:,:,None,:]).mean(2),
              np.broadcast_to(np.log1p(runner-best),s.shape)]
    return np.concatenate(fields,axis=2)


def permitted(score,n=10):
    return np.eye(6,dtype=bool)[choices(score,n)].any(1)


class Ranking(nn.Module):
    """Shared scores plus the best competing evidence for one-swap and cyclic neighbors."""
    def __init__(self,n,kind):
        super().__init__()
        self.kind = kind
        self.register_buffer('adjacent',torch.LongTensor(NBR),persistent=False)
        self.register_buffer('cyclic',torch.LongTensor(OPPOSITE),persistent=False)
        if kind=='method':
            self.body = nn.Sequential(nn.Linear(n,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,10))
        elif kind=='linear':
            self.body = nn.Linear(n,1,bias=False)
        else:
            self.encode = nn.Sequential(nn.Linear(n,32),nn.SiLU(),nn.Linear(32,12),nn.SiLU())
            self.body = nn.Sequential(nn.Linear(12 if kind=='flat' else 36,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self,x):
        if self.kind=='method':
            return self.body(x)
        if self.kind=='linear':
            return self.body(x).squeeze(-1)
        h = self.encode(x)
        if self.kind!='flat':
            a = h[:,self.adjacent].amax(2)
            b = h[:,self.cyclic].amax(2)
            h = torch.cat((h,h-a,h-b),-1)
        return self.body(h).squeeze(-1)


def standardize(x,m):
    return torch.as_tensor(((x-m['mu'])/m['sd']).clip(-6,6),dtype=torch.float32)


def best_allowed(values,score,kind):
    if kind=='method':
        table = choices(score)
        return table[np.arange(len(score)),values.argmax(1)]
    mask = permitted(score,8 if kind=='eight' else 10)
    return np.where(mask,values,-np.inf).argmax(1)


def errors(pred,labels,valid):
    bad = (pred!=labels)|~valid
    n = int(bad.sum())
    repeated = int(bad.reshape(-1,4).all(1).sum())
    return [n+2*repeated,n,repeated]


def fit(train,valid,kind,seed=44):
    torch.manual_seed(seed)
    x = representation(train['score'],kind)
    ok = train['valid']
    m = dict(mu=x[ok].reshape(-1,x.shape[-1]).mean(0).tolist(),
             sd=x[ok].reshape(-1,x.shape[-1]).std(0).clip(min=.05).tolist())
    z = standardize(x[ok],m)
    a = standardize(representation(valid['score'],kind),m)
    net = Ranking(z.shape[-1],kind)
    y = torch.as_tensor(train['y'][ok],dtype=torch.long)
    val = torch.as_tensor(valid['y'],dtype=torch.long)
    if kind=='method':
        y = (torch.LongTensor(choices(train['score'][ok]))==y[:,None]).float()
        val = (torch.LongTensor(choices(valid['score']))==val[:,None]).float()
    loss = F.binary_cross_entropy_with_logits if kind=='method' else F.cross_entropy
    optimizer = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.015)
    history = []
    best = None
    for epoch in range(1,31):
        net.train()
        for idx in torch.randperm(len(y)).split(384):
            value = loss(net(z[idx]),y[idx])
            optimizer.zero_grad()
            value.backward()
            optimizer.step()
        if epoch%3:
            continue
        net.eval()
        with torch.no_grad():
            out = net(a)
            pred = best_allowed(out.numpy(),valid['score'],kind)
            row = [*errors(pred,valid['y'],valid['valid']),float(loss(out,val)),epoch]
            history.append(row)
            if best is None or row<best:
                best = row
                checkpoint = {k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(checkpoint)
    m.update(history=history,selected=best,seed=seed,parameters=sum(p.numel() for p in net.parameters()))
    return net.eval(),m


@torch.no_grad()
def values(score,net,meta):
    z = standardize(representation(score,net.kind),meta)
    return torch.cat([net(x) for x in z.split(1024)]).numpy()


def posterior(logits,temperature):
    s = logits.astype(float)
    p = np.exp((s-s.max(1,keepdims=True))/temperature)
    return p/p.sum(1,keepdims=True)


def decision(a,prob,n=10):
    mask = permitted(a['score'],n)
    p = np.where(mask,prob,-1.).argmax(1)
    i = np.arange(len(p))
    return p,prob[i,p]-prob[i,a['initial']]


def protect(a,prob,cut,n=10):
    p,gain = decision(a,prob,n)
    return np.where(gain>cut,p,a['initial'])


def calibrate(a,logits):
    valid,y = a['valid'],a['y']
    temps = []
    for temp in np.geomspace(.25,8,81):
        p = posterior(logits,temp)
        nll = -np.log(p[np.arange(len(y)),y].clip(min=1e-12))[valid].mean()
        temps.append([float(nll),float(temp)])
    temp = min(temps)[1]
    prob = posterior(logits,temp)
    sweep = []
    for t in (0,.01,.025,.05,.10,.15,.20,.3,.4,.5,.7,1.):
        pred = protect(a,prob,t)
        n = int(((pred!=a['initial'])&valid).sum())
        sweep.append([*errors(pred,y,valid),n,t])
    return dict(temperature=temp,cut=min(sweep)[-1],sweep=sweep,nll=min(temps)[0])


def controls(train):
    m = {}
    for key,grid in [('grids',GRID),('anisotropic',ANISO)]:
        r = []
        for i,setting in enumerate(grid):
            r.append([*errors(train[key][:,i],train['y'],train['valid']),i,setting])
        m[key] = sorted(r)
    return m


def restore():
    config = json.loads((ROOT/'model.json').read_text())
    weights = torch.load(ROOT/'ranking.pt',map_location='cpu',weights_only=True)
    nets = {}
    for k in KINDS:
        model = Ranking(len(config[k]['mu']),k)
        model.load_state_dict(weights[k])
        nets[k] = model.eval()
    return config,nets


def main():
    torch.set_num_threads(2)
    train = load(FITTING)
    val = load(TUNING)
    cal = load(CALIBRATING)
    m = dict(controls=controls(train),rules=RULES)
    weights = {}
    for kind in KINDS:
        net,meta = fit(train,val,kind)
        weights[kind] = net.state_dict()
        if kind!='method':
            meta.update(calibrate(cal,values(cal['score'],net,meta)))
        print(kind,meta['selected'],meta.get('cut'),meta.get('temperature'),flush=True)
        m[kind] = meta
    torch.save(weights,ROOT/'ranking.pt')
    (ROOT/'model.json').write_text(json.dumps(m,indent=2)+'\n')


if __name__=='__main__':
    main()
