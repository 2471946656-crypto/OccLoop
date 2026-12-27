"""Discount stale permutation evidence after accumulated predictive surprise."""
import csv
import json
from pathlib import Path
import numpy as np
from b07 import P,soft
from b12 import execute
from b122 import evidence

ROOT = Path("b13")
CONFIG = json.loads(Path("b12/config.json").read_text())["params"]
METHODS = ['none','fixed','slow','reset','trust']


def read(start):
    with np.load(ROOT/f'rgb{start}.npz') as f:
        ref = np.repeat(f['entry'].mean((3,4)),2,axis=0)
        top,second = f['exit'].reshape(-1,40,2,3,16,3).mean(4).transpose(2,0,1,3,4)
    return ref,top,second


def targets(start):
    with np.load(ROOT/f'{start}.npz') as f:
        y = (f['truth'][:,None]==P).all(2).argmax(1).reshape(-1,40)
    with np.load(ROOT/f'order{start}.npz') as f:
        return np.repeat(y,2,axis=0),f['mode'],f['switch']


def memory(z,method):
    n = len(z)
    counts = np.zeros((n,6))
    debt = np.zeros(n)
    utility = np.zeros(n)
    history = []
    for v in z.swapaxes(0,1):
        prior = (counts+1)/(counts.sum(1,keepdims=True)+6)
        weight = np.ones(n)
        if method=='trust':
            weight = np.clip(.6+1.8*utility,0,1)
        used = weight[:,None]*prior+(1-weight[:,None])/6
        pred = (v+np.log(used)).argmax(1)
        # The current innovation affects only subsequent groups.
        ev = soft(v)
        gain = np.log(6*(ev*prior).sum(1))
        debt = np.maximum(0,.9*debt-gain)
        reset = (debt>1.2)&(method in ('reset','trust'))
        history.append((pred,weight.copy(),reset,prior.max(1),gain))
        counts *= {'none':0,'fixed':.9}.get(method,.98)
        counts[reset] *= .05
        if method!='none':
            counts += ev
        utility = .75*utility+.25*gain
        utility[reset] = 0
        debt[reset] = 0
    return tuple(np.stack(v,1) for v in zip(*history))


def streams(start,methods=METHODS,fn=memory):
    data = read(start)
    for k in ['rnn','step','six','four']:
        log = execute(data,k,'qwr',CONFIG[k])
        z = evidence(data,log)
        for method in methods:
            pred,*trace = fn(z,method)
            if method=='none':
                pred = log['pred']
            yield k+'_'+method,pred,log['release'],log['query'],trace


def select(methods=METHODS,fn=memory):
    y,_,_ = targets(120000)
    scores = {name:int(((pred!=y)&keep).sum())
              for name,pred,keep,_,_ in streams(120000,methods,fn)}
    rule = min((k for k in scores if not k.startswith('rnn')),key=scores.get)
    return rule,scores


def run(start,methods=METHODS,fn=memory,target='rnn_trust'):
    rule,dev = select(methods,fn)
    y,mode,switch = targets(start)
    j = np.arange(40)[None,:]-switch[:,None]
    stats = dict(rule=rule,dev=dev)
    errors = {}
    with (ROOT/f'{start}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['episode','branch','step','method','truth','pred','release','query',
                         'weight','reset','peak','gain'])
        for name,pred,keep,q,trace in streams(start,methods,fn):
            weight,reset,peak,gain = trace
            assert (keep.reshape(-1,10).sum(1)==8).all() and (q.reshape(-1,10).sum(1)==5).all()
            bad = pred!=y
            log = stats[name] = {}
            for b,key in enumerate(['control','multi']):
                err = (bad&keep)[b::2]
                if b:
                    errors[name] = err.sum(1)[mode!=0]
                log[key] = dict(wrong=[int(err[mode==k].sum()) for k in range(3)],
                    changed=int(err[mode!=0].sum()),all_changed=int(bad[b::2][mode!=0].sum()),
                    first5=int((bad[b::2]&(mode[:,None]!=0)&(j>=0)&(j<5)).sum()),
                    after=int((err&(mode[:,None]!=0)&(j>=0)).sum()),
                    after_n=int((keep[b::2]&(mode[:,None]!=0)&(j>=0)).sum()),
                    resets=[int(reset[b::2][mode==k].sum()) for k in range(3)],
                    hit5=int(((reset[b::2]&(j>=0)&(j<5)).any(1)&(mode!=0)).sum()))
            for i,t in np.ndindex(y.shape):
                writer.writerow([i//2,i%2,t,name,y[i,t],pred[i,t],int(keep[i,t]),int(q[i,t]),
                                 round(weight[i,t],6),int(reset[i,t]),round(peak[i,t],6),round(gain[i,t],6)])
    for name,d in errors.items():
        draw = np.random.default_rng(13).choice(d-errors[target],(10000,len(d)))
        stats[name]['ci'] = np.percentile(draw.mean(1)/32,[1.25,98.75]).tolist()
    (ROOT/f'{start}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(rule,[(k,s['multi']['wrong'],s['multi']['changed'],s['multi']['first5'],s['ci'])
                for k,s in stats.items() if k.startswith('rnn') or k==rule])


if __name__=='__main__':
    run(122000)
