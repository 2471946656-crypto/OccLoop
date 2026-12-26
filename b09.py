"""Self-supervised prediction of lane lighting before the next group."""
from pathlib import Path
import csv
import json
import numpy as np
from b07 import P
from b08 import gate

ROOT = Path('b09')


def read(start,trim=False):
    with np.load(ROOT/f'rgb{start}.npz') as f:
        ref = f['entry'].mean((3,4))
        rgb = f['exit'].reshape(len(ref),30,2,3,16,3).astype(float)
    if trim:
        rgb = np.sort(rgb,axis=4)[:,:,:,:,3:-3]
    obs = rgb.mean((2,4))
    # Closed group cancels the unknown permutation in the average.
    x = (obs-obs.mean(2,keepdims=True))/10
    return ref,obs,x


def labels(start):
    with np.load(ROOT/f'{start}.npz') as f:
        return (f['truth'][:,None]==P).all(2).argmax(1).reshape(-1,30)


def fit(x):
    rng = np.random.default_rng(91)
    a = x.transpose(1,0,2,3).reshape(30,-1,1)
    weights = [rng.normal(0,.24,size=s) for s in [(1,8),(8,8),(8,1)]]
    m,v = [[np.zeros_like(w) for w in weights] for _ in range(2)]
    for step in range(1,151):
        w,u,o = weights
        states = [np.zeros((a.shape[1],8))]
        for frame in a[:-1]:
            states.append(np.tanh(frame@w+states[-1]@u))
        grad = [np.zeros_like(w) for w in weights]
        dh = 0
        for i in reversed(range(29)):
            h = states[i+1]
            dy = (h@o-a[i+1])/a[1:].size
            grad[2] += h.T@dy
            dz = (dy@o.T+dh)*(1-h*h)
            grad[0] += a[i].T@dz
            grad[1] += states[i].T@dz
            dh = dz@u.T
        for par,g,b,c in zip(weights,grad,m,v):
            b[:] = .9*b+.1*g
            c[:] = .999*c+.001*g*g
            par -= .015*(b/(1-.9**step))/(np.sqrt(c/(1-.999**step))+1e-8)
    return weights


def recurrent(x,weights,lr=0):
    w,u,o = weights
    h = np.zeros((len(x),9,8))
    head = np.tile(o,(len(x),1,1))
    out = []
    for frame in x.swapaxes(0,1):
        pred = h@head
        out.append(pred.reshape(-1,3,3))
        current = frame.reshape(-1,9,1)
        # Update after emitting prediction, never using assignment labels.
        head += lr*(h.transpose(0,2,1)@(current-pred))/9
        h = np.tanh(current@w+h@u)
    return np.stack(out,1)


def classical(x,alpha,beta,reset):
    level = np.zeros_like(x[:,0])
    speed = np.zeros_like(level)
    out = []
    for frame in x.swapaxes(0,1):
        forecast = level+speed
        out.append(forecast)
        err = frame-forecast
        jump = np.mean(err**2,(1,2),keepdims=True)>reset
        level = forecast+np.where(jump,.85,alpha)*err
        speed = np.where(jump,0,.85*speed+beta*err)
    return np.stack(out,1)


def match(data,bias):
    ref,obs,x = data
    corrected = obs-10*bias
    dist = ((corrected[:,:,P]-ref[:,:,None])**2).sum((-1,-2))
    top = np.sort(dist,axis=2)
    return dist.argmin(2),top[:,:,1]-top[:,:,0]


def release(gap,cut):
    keep = np.zeros_like(gap,bool)
    for row,selected in zip(gap,keep):
        for t,value in enumerate(row):
            if t%10==0:
                left = 8
            selected[t] = gate(value,cut,left,10-t%10)
            left -= int(selected[t])
    return keep


def choose(data,y,bias):
    pred,gap = match(data,bias)
    wrong = pred!=y
    return min((int((wrong&release(gap,t)).sum()),int(wrong.sum()),float(t))
               for t in np.quantile(gap,[.1,.15,.2,.25,.3,.35]))


def develop(train,dev,y):
    weights = fit(train[2])
    x = dev[2]
    grid = [(a,b,r) for a in [.1,.2,.35,.5,.7] for b in [0,.02,.08,.15] for r in [.65,1.25,100]]
    rule = min(grid,key=lambda cfg:choose(dev,y,classical(x,*cfg)))
    lr = min([0,.01,.05,.1,.2],key=lambda k:choose(dev,y,recurrent(x,weights,k)))
    return weights,rule,lr


def mixture(x,experts):
    # Use only past prediction losses to choose a timescale.
    stack = np.stack(experts,2)
    loss = ((stack-x[:,:,None])**2).mean((-1,-2))
    state = np.zeros_like(loss[:,0])
    out = []
    for t in range(x.shape[1]):
        z = -4*state
        a = np.exp(z-z.max(1,keepdims=True))
        weights = a/a.sum(1,keepdims=True)
        out.append((stack[:,t]*weights[:,:,None,None]).sum(1))
        state = .65*state+loss[:,t]
    return np.stack(out,1)


def methods(data,model):
    w,cfg,lr = model
    x = data[2]
    rule = classical(x,*cfg)
    rnn = recurrent(x,w,lr)
    bank = [rule,np.zeros_like(x),classical(x,.7,0,100),classical(x,.35,.15,.65)]
    return dict(rule=rule,rnn=rnn,bank=mixture(x,bank),hybrid=mixture(x,bank+[rnn]),
                frozen_head=recurrent(x,w),no_memory=np.zeros_like(x))


def run(start,trim=False):
    tag = str(start)+('_trim' if trim else '')
    train,dev,test = [read(s,trim) for s in (70000,72000,start)]
    yd = labels(72000)
    model = develop(train,dev,yd)
    np.savez(ROOT/f'weights{int(trim)}.npz',*model[0])
    cuts = {k:choose(dev,yd,b)[2] for k,b in methods(dev,model).items()}
    stats = dict(config=model[1],online_rate=model[2],cuts=cuts)
    errors,common = {},{}
    with (ROOT/f'{tag}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['episode','step','method','truth','prediction','gap','release','forecast_mse'])
        for name,bias in methods(test,model).items():
            pred,gap = match(test,bias)
            keep = release(gap,cuts[name])
            y = labels(start)
            wrong = pred!=y
            common[name] = int((wrong&release(gap,cuts["rule"])).sum())
            errors[name] = (wrong&keep).sum(1)
            mse = ((bias-test[2])**2).mean((2,3))
            stats[name] = dict(released=int(keep.sum()),wrong=int(errors[name].sum()),
                total_wrong=int(wrong.sum()),forecast_mse=float(mse.mean()))
            for i,t in np.ndindex(y.shape):
                writer.writerow([i,t,name,y[i,t],pred[i,t],gap[i,t],int(keep[i,t]),mse[i,t]])
    stats['common_cut_wrong'] = common
    diff = errors['bank']-errors['hybrid']
    stats['bank_hybrid_ci'] = np.percentile(np.random.default_rng(9).choice(
        diff,(10000,len(diff))).mean(1)/24,[2.5,97.5]).tolist()
    for key in ('rule','no_memory','frozen_head'):
        d = errors[key]-errors['rnn']
        draws = np.random.default_rng(9).choice(d,(10000,len(d)))
        stats[key+'_ci'] = np.percentile(draws.mean(1)/24,[2.5,97.5]).tolist()
    (ROOT/f'{tag}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(tag,model[1:],[(k,stats[k]['wrong'],stats[k]['total_wrong'],common[k]) for k in errors],stats['bank_hybrid_ci'],stats['rule_ci'])


if __name__=='__main__':
    run(73000)
    run(75000)
    run(75000,True)
