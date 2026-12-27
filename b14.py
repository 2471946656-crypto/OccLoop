"""Counterfactual memory selection with exogenous camera observations."""
from pathlib import Path
import numpy as np
import csv
import json
from b13 import read, CONFIG, execute, evidence, soft, P, select
from b131 import history, ALL

ROOT = Path("b14")


def observe(start,k):
    if start<130000:
        data = read(start)
    else:
        with np.load(ROOT/f'rgb{start}.npz') as f:
            ref = np.repeat(f['entry'].mean((3,4)),2,axis=0)
            top,second = f['exit'].reshape(-1,40,2,3,16,3).mean(4).transpose(2,0,1,3,4)
        data = ref,top,second
    log = execute(data,k,'qwr',CONFIG[k])
    return evidence(data,log),log


def prior(c):
    return (1+c)/(6+c.sum(-1,keepdims=True))


def choices(c,e):
    return np.stack([c,.9*c+e,e],1)


def features(c,e,recent,last):
    p = prior(c)
    dot = lambda a,b:(a*b).sum(1)
    return np.column_stack([c.sum(1)/10,p.max(1),dot(p,p),e.max(1),dot(p,e),
        dot(recent,e),dot(recent,p),dot(last,e),dot(last,p),recent.max(1),
        (p.argmax(1)==e.argmax(1)),np.ones(len(c))])


def forward(w,x):
    hidden = np.tanh(x@w[0])
    return hidden@w[1],hidden


def rollout(options,future):
    # First action changes, all subsequent steps use the same write policy.
    c = options.copy()
    pay = np.zeros(c.shape[:2])
    for frame in future:
        e = frame[:,None]
        pay += np.log(6*(prior(c)*e).sum(2))
        c = .9*c+e
    return pay/len(future)


def trace(z,w=None,horizon=0,seed=0,ban=None):
    rng = np.random.default_rng(seed)
    ev = soft(z).swapaxes(0,1)
    c = np.zeros_like(ev[0])
    recent = last = prior(c)
    samples,rows = [],[]
    for t,e in enumerate(ev):
        pred = (z[:,t]+np.log(prior(c))).argmax(1)
        opts = choices(c,e)
        x = features(c,e,recent,last)
        if w is None:
            action = rng.choice(3,len(e),p=[.15,.8,.05])
            values = np.zeros((len(e),3))
        else:
            values,_ = forward(w,x)
            if ban is not None:
                values[:,ban] = -1e6
            action = values.argmax(1)
        rows.append(np.column_stack([pred,action,values]))
        if horizon and t+horizon<len(ev):
            pay = rollout(opts,ev[t+1:t+1+horizon])
            samples.append((x,pay-pay.mean(1,keepdims=True)))
        c = opts[np.arange(len(e)),action]
        recent,last = .55*recent+.45*e,e
    return np.stack(rows,1),samples


def train(horizon):
    z = np.concatenate([observe(s,'rnn')[0] for s in (122000,126000)])
    rng = np.random.default_rng(14)
    w = [rng.normal(0,.2,size=s) for s in [(12,16),(16,3)]]
    pool = trace(z,None,horizon,14)[1]
    for phase in range(2):
        if phase:
            pool += trace(z,w,horizon)[1]
        x,y = [np.concatenate(a) for a in zip(*pool)]
        m,v = [[np.zeros_like(a) for a in w] for _ in range(2)]
        for i in range(1,601):
            idx = rng.integers(len(x),size=256)
            score,h = forward(w,x[idx])
            d = (score-y[idx])/len(idx)
            grad = [x[idx].T@((d@w[1].T)*(1-h*h)),h.T@d]
            for a,g,b,f in zip(w,grad,m,v):
                b[:] = .9*b+.1*g
                f[:] = .999*f+.001*g*g
                a -= .006*(b/(1-.9**i))/(np.sqrt(f/(1-.999**i))+1e-8)
    np.savez(ROOT/f'net{horizon}.npz',*w)
    return w


def evaluate(start,models,target):
    rule,dev = select(ALL,history)
    k,method = rule.split('_')
    z,log = observe(start,'rnn')
    other,baseline = observe(start,k)
    policies = {m:(history(z,m)[0],log) for m in ALL}
    policies[rule] = history(other,method)[0],baseline
    decisions = {}
    for name,w in models.items():
        rows,_ = trace(z,w)
        decisions[name] = rows
        policies[name] = rows[:,:,0].astype(int),log
        policies[k+'_'+name] = trace(other,w)[0][:,:,0].astype(int),baseline
    with np.load(ROOT/f'{start}.npz') as f:
        y = (f['truth'][:,None]==P).all(2).argmax(1).reshape(-1,40)
    with np.load(ROOT/f'order{start}.npz') as f:
        mode,switch = f['mode'],f['switch']
    stats = dict(rule=rule,dev=dev)
    errors = {}
    with (ROOT/f'{start}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['episode','branch','step','method','truth','pred','read','release',
                         'action','hold','write','clear'])
        for name,(pred,record) in policies.items():
            keep = record['release']
            result = stats[name] = {}
            for branch,label in enumerate(['control','multi']):
                wrong = pred[branch::2]!=y
                err = wrong&keep[branch::2]
                j = np.arange(40)[None,:]-switch[:,None]
                result[label] = dict(wrong=[int(err[mode==i].sum()) for i in range(3)],
                    changed=int(err[mode!=0].sum()),all_changed=int(wrong[mode!=0].sum()),
                    early=int((wrong&(mode[:,None]!=0)&(j>=0)&(j<5)).sum()))
                if branch:
                    errors[name] = err.sum(1)[mode!=0]
            if name in decisions:
                result['actions'] = np.bincount(decisions[name][1::2,:-1,1].astype(int).ravel(),minlength=3).tolist()
            for i,t in np.ndindex(pred.shape):
                details = decisions[name][i,t,1:].round(7) if name in decisions else ['']*4
                writer.writerow([i//2,i%2,t,name,y[i//2,t],pred[i,t],int(record['query'][i,t]),int(keep[i,t]),*details])
    for name,d in errors.items():
        draw = np.random.default_rng(14).choice(d-errors[target],(10000,len(d)))
        stats[name]['ci'] = np.percentile(draw.mean(1)/32,[1.25,98.75]).tolist()
    (ROOT/f'{start}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(rule,[(k,stats[k]['multi']['changed']) for k in errors])
    for k in [rule,'fixed',target]:
        print(k,stats[k])


if __name__=='__main__':
    evaluate(130000,{'cf3':train(3)},'cf3')
