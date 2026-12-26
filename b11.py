"""Self-supervised recurrent choice of timescale, no event input."""
from pathlib import Path
import csv
import json
import numpy as np
from b09 import P, match, choose, release, mixture, classical
from b07 import soft

ROOT = Path('b11')


def read(start,repair=False):
    with np.load(ROOT/f'rgb{start}.npz') as f:
        ref = np.repeat(f['entry'].mean((3,4)),2,axis=0)
        views = f['exit'].reshape(-1,30,2,3,16,3).mean(4)
    obs = views.mean(2)
    if repair:
        # B10 local view selection on disagreement.
        diff = np.abs(views[:,:,0]-views[:,:,1]).max(3)
        i,t = np.where(diff.max(2)>12)
        lane = diff[i,t].argmax(1)
        candidates = views[i,t,:,lane]
        residual = obs[i,t].sum(1)-obs[i,t,lane]-ref[i,t].sum(1)
        best = ((residual[:,None]+candidates)**2).sum(2).argmin(1)
        obs[i,t,lane] = candidates[np.arange(len(i)),best]
    return ref,obs,(obs-obs.mean(2,keepdims=True))/10


def truth(start):
    with np.load(ROOT/f'{start}.npz') as f:
        y = (f['truth'][:,None]==P).all(2).argmax(1).reshape(-1,30)
    return np.repeat(y,2,axis=0)


def experts(x):
    return [classical(x,.2,.08,1.25),np.zeros_like(x),
            classical(x,.7,0,100),classical(x,.35,.15,.65),
            classical(x,.12,0,100),classical(x,.45,0,.7)]


def inputs(x):
    stack = np.stack(experts(x),2)
    delta = x[:,:,None]-stack
    loss = (delta**2).mean((3,4))
    align = np.zeros_like(loss)
    align[:,1:] = (delta[:,1:]*delta[:,:-1]).mean((3,4))
    z = np.concatenate([np.log1p(loss),np.tanh(align),np.ones_like(loss[:,:,:1])],2)
    return z[:,:-1],stack[:,1:]


def forward(weights,z,bank):
    w,u,o = weights
    states = [np.zeros((len(z),8))]
    for frame in z.swapaxes(0,1):
        states.append(np.tanh(frame@w+states[-1]@u))
    a = soft(np.stack(states[1:],1)@o)
    pred = (bank*a[:,:,:,None,None]).sum(2)
    return pred,a,states


def fit(x):
    z,bank = inputs(x)
    rng = np.random.default_rng(111)
    weights = [rng.normal(0,.2,s) for s in [(13,8),(8,8),(8,6)]]
    m,v = [[np.zeros_like(w) for w in weights] for _ in range(2)]
    for step in range(1,121):
        pred,a,h = forward(weights,z,bank)
        residual = pred-x[:,1:]
        da = (residual[:,:,None]*bank).sum((3,4))/residual.size
        dl = a*(da-(a*da).sum(2,keepdims=True))
        grad = [np.zeros_like(w) for w in weights]
        dh = 0
        for t in reversed(range(z.shape[1])):
            grad[2] += h[t+1].T@dl[:,t]
            dz = (dh+dl[:,t]@weights[2].T)*(1-h[t+1]**2)
            grad[0] += z[:,t].T@dz
            grad[1] += h[t].T@dz
            dh = dz@weights[1].T
        for w,g,b,c in zip(weights,grad,m,v):
            b[:] = .9*b+.1*g
            c[:] = .999*c+.001*g*g
            w -= .016*(b/(1-.9**step))/(np.sqrt(c/(1-.999**step))+1e-8)
    return weights


def model(x,w):
    pred,_,_ = forward(w,*inputs(x))
    return np.concatenate([np.zeros_like(x[:,:1]),pred],1)


def rules(x):
    bank = experts(x)
    yield 'b09',mixture(x,bank[:4])
    yield 'six',mixture(x,bank)
    for a in [.12,.25,.45,.7]:
        for b in [0,.08]:
            for r in [.45,.9,1.5,100]:
                yield f'{a}_{b}_{r}',classical(x,a,b,r)


def detect(bias):
    # One candidate change per stream. Compare current forecast to the two
    # remembered regimes. Zero means no alert, 1 ongoing, 2 returned.
    state = np.zeros(bias.shape[:2],int)
    for i,seq in enumerate(bias):
        anchor = candidate = None
        for t in range(4,len(seq)):
            b = seq[t]
            if anchor is None:
                prev = seq[t-4:t].mean(0)
                if np.mean((b-prev)**2)>.42:
                    anchor,candidate = prev,b.copy()
            if anchor is not None:
                if np.mean((b-anchor)**2)<np.mean((b-candidate)**2):
                    state[i,t] = 2
                else:
                    state[i,t] = 1
                    candidate = .75*candidate+.25*b
    return state


def direction(bias):
    # A return requires a recent movement against the stored change vector.
    calls = np.zeros(bias.shape[:2],int)
    for i,seq in enumerate(bias):
        vector = None
        returned = False
        for t in range(4,len(seq)):
            movement = seq[t]-seq[t-2]
            if vector is None and np.mean(movement**2)>.22:
                vector = movement
                trigger = t
            if vector is not None:
                if t>=trigger+2 and (movement*vector).sum()<-.42*(vector**2).sum():
                    returned = True
                calls[i,t] = 2 if returned else 1
    return calls


def evaluate(start,bias,cut,data):
    state = detect(bias)
    second = direction(bias)
    pred,gap = match(data,bias)
    keep = release(gap,cut)
    # All scoring metadata loaded after predictions and decisions.
    y = truth(start)
    with np.load(ROOT/f'events{start}.npz') as f:
        onset,end,base,shift = f.values()
    pref = bias.reshape(-1,2,30,3,3)*10-base[:,None]
    decision = ((pref-shift[:,None,None])**2).sum((3,4))<(pref**2).sum((3,4))
    correct = decision==np.arange(2)[None,:,None]
    paired = np.arange(len(end))
    for i,e in enumerate(end):
        assert np.array_equal(bias[2*i,:e+1],bias[2*i+1,:e+1])
        assert np.array_equal(pred[2*i,:e],pred[2*i+1,:e])
    acc = [float(correct[paired,:,end+k].mean()) for k in [0,1,3,6]]
    err = pred!=y
    count = (err&keep).reshape(-1,60).sum(1)
    stats = dict(cut=cut,wrong=int(count.sum()),all_wrong=int(err.sum()),
                 by_branch=(err&keep).reshape(-1,2,30).sum((0,2)).tolist(),accuracy=acc)
    states = state.reshape(-1,2,30)
    stats['false_early'] = int(sum(bool(states[i,0,:t+1].any()) for i,t in enumerate(onset)))
    stats['online'] = []
    for k in [0,1,3,6]:
        calls = states[paired,:,end+k]
        stats['online'].append([int((calls[:,0]==2).sum()),int((calls[:,1]==1).sum()),int((calls==0).sum())])
    calls = second.reshape(-1,2,30)[paired,:,end+3]
    stats['direction'] = [int((calls[:,0]==2).sum()),int((calls[:,1]==1).sum()),int((calls==0).sum())]
    stats['direction_early'] = int(sum(bool(second[2*i,:t+1].any()) for i,t in enumerate(onset)))
    return stats,count,[pred,gap,keep,y,decision.reshape(-1,30),state,second]


def run(start,repair=False):
    tag = str(start)+('_repair' if repair else '')
    dev,test = [read(s,repair) for s in [92000,start]]
    yd = truth(92000)
    w = fit(read(90000,repair)[2])
    np.savez(ROOT/f'weights{int(repair)}.npz',*w)
    tune = {k:choose(dev,yd,b) for k,b in rules(dev[2])}
    best = min(tune,key=tune.get)
    stats,errors = dict(best=best,dev=tune),{}
    candidates = dict(rules(test[2]))
    methods = dict(rule=(candidates[best],tune[best][2]),
                   b09=(candidates['b09'],tune['b09'][2]),
                   six=(candidates['six'],tune['six'][2]))
    for name,params in [('rnn',w),('no_state',[w[0],w[1]*0,w[2]])]:
        cut = choose(dev,yd,model(dev[2],params))[2]
        methods[name] = model(test[2],params),cut
    with (ROOT/f'{tag}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['episode','branch','step','method','truth','prediction','gap','release','closer_to_shift','online_state','direction'])
        for name,(bias,cut) in methods.items():
            stats[name],errors[name],(pred,gap,keep,y,dec,state,second) = evaluate(start,bias,cut,test)
            stats[name]['shared_cut'] = int(((pred!=y)&release(gap,tune[best][2])).sum())
            for i,t in np.ndindex(pred.shape):
                writer.writerow([i//2,i%2,t,name,y[i,t],pred[i,t],gap[i,t],int(keep[i,t]),int(dec[i,t]),state[i,t],second[i,t]])
    for name in methods:
        d = errors[name]-errors['rnn']
        draws = np.random.default_rng(11).choice(d,(10000,len(d)))
        stats[name]['ci'] = np.percentile(draws.mean(1)/48,[2.5,97.5]).tolist()
    (ROOT/f'{tag}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(tag,best,[(k,stats[k]['wrong'],stats[k]['shared_cut'],stats[k]['online'][2],stats[k]['false_early'],stats[k]['ci']) for k in methods])


if __name__=='__main__':
    run(93000)
    run(95000)
    run(95000,True)
    run(97000,True)
