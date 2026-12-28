"""Learn only mixture weights. Per-expert score scales and a strong constant pool use fitting jobs."""
import json
import numpy as np
import torch
from torch.nn import functional as F

from b444_dev import load
from b444_mix import (Gate, components, representation, features, NAMES, OUT, predict, baselines,
                      logprob, RUNS, restore)


def weights(row):
    g = row['group']
    ok = row['ok']
    count = np.bincount(g[ok])
    return ok*len(g)/(len(count)*count[g])


def temperature(score,row):
    w = weights(row)
    i = np.arange(len(score))
    # Exact 1 included. Only affects probability quality for a single expert.
    candidates = []
    for t in np.geomspace(2.**-8,2.**5,66):
        lp = logprob(score/t)
        loss = -np.mean(w*lp[i,row['label']])
        candidates.append((float(loss),float(t)))
    return min(candidates)[1]


def static_fit(lp,row):
    p = np.exp(lp[np.arange(len(lp)),row['label']])
    w = weights(row)
    a = np.ones(p.shape[1])/p.shape[1]
    for _ in range(3000):
        q = a*p
        new = (w[:,None]*q/q.sum(1,keepdims=True).clip(min=1.e-200)).mean(0)
        new = new.clip(min=1.e-10)
        new /= new.sum()
        if np.max(abs(a-new))<1.e-9:
            break
        a = new
    return a.tolist()


def scores(lp,row):
    pred = lp.argmax(1)
    w = weights(row)
    err = (pred!=row['label'])|~row['ok']
    rate = [float(err[row['group']==g].mean()) for g in range(12)]
    loss = -np.mean(w*lp[np.arange(len(lp)),row['label']])
    return [float(np.mean(rate)),int(err.sum()),float(loss)]


def prepare(train,val):
    T = [temperature(x,train) for x in train['logit'].transpose(2,0,1)]
    controls = dict(T=T,components=NAMES,variant='gate')
    _,_,lp = representation(train['logit'],controls)
    best = sorted([*scores(a,train),i,NAMES[i]] for i,a in enumerate(lp.transpose(2,0,1)))
    controls.update(fixed=static_fit(lp,train),anchor_index=best[0][3],ranking=best)
    controls['validation'] = {k:scores(a,val) for k,a in baselines(val,controls).items()}
    print('single',best[0],'fixed',controls['validation']['fixed'],flush=True)
    (OUT/'controls.json').write_text(json.dumps(controls,indent=2)+'\n')
    return controls


def fit(name,train,val,base):
    torch.manual_seed(RUNS[name])
    fields = components(name)
    cfg = dict(variant=name,components=fields,seed=RUNS[name],
               T=[base['T'][NAMES.index(k)] for k in fields])
    x,_,_ = representation(train['logit'],cfg)
    cfg.update(mean=x.mean(0).tolist(),sd=x.std(0).clip(min=.08).tolist())
    x,p,lp = features(train,cfg)
    pre = torch.tensor(p,dtype=torch.float32)
    truth = torch.tensor(lp[np.arange(len(lp)),train['label']],dtype=torch.float32)
    w = torch.tensor(weights(train),dtype=torch.float32)
    net = Gate(x.shape[-1],len(fields),name=='linear_gate')
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.055)
    best = None
    history = []
    for epoch in range(1,37):
        net.train()
        for idx in torch.randperm(len(x)).split(384):
            residual = net(x[idx])
            logw = F.log_softmax(pre[idx]+residual,dim=1)
            ll = torch.logsumexp(logw+truth[idx],dim=1)
            penalty = .0015*(residual**2).mean(1)
            loss = ((penalty-ll)*w[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
        if epoch%3:
            continue
        net.eval()
        val_score,_ = predict(val,net,cfg)
        rate,n,nll = scores(val_score,val)
        key = [rate+.08*nll,rate,n,nll,epoch]
        history.append(key)
        if best is None or key<best:
            best = key
            checkpoint = {k:v.detach().clone() for k,v in net.state_dict().items()}
    cfg.update(selected=best,history=history,parameters=sum(p.numel() for p in net.parameters()))
    print(name,best,flush=True)
    torch.save(checkpoint,OUT/(name+'.pt'))
    (OUT/(name+'.json')).write_text(json.dumps(cfg,indent=2)+'\n')


def main():
    torch.set_num_threads(2)
    train,val = load('fit'),load('val')
    base = prepare(train,val)
    for name in RUNS:
        fit(name,train,val,base)
    cal = load('cal')
    score,_ = predict(cal,*restore('gate'))
    anchor = baselines(cal,base)['initial']
    config = dict(final=temperature(score,cal),initial=temperature(anchor,cal))
    (OUT/'calibration.json').write_text(json.dumps(config,indent=2)+'\n')


if __name__=='__main__':
    main()
