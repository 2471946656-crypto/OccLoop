"""B12 operating points, paired evaluation and trace export."""
import csv
import json
from pathlib import Path
import numpy as np
from b12_policy import stream, P

ROOT = Path('b12')
ROUTERS = ['rnn','six','four','step']


def read(start):
    with np.load(ROOT/f'rgb{start}.npz') as f:
        ref = np.repeat(f['entry'].mean((3,4)),2,axis=0)
        top,other = f['exit'].reshape(-1,40,2,3,16,3).mean(4).transpose(2,0,1,3,4)
    return ref,top,other


def labels(start):
    with np.load(ROOT/f'{start}.npz') as f:
        y = (f['truth'][:,None]==P).all(2).argmax(1).reshape(-1,40)
    return np.repeat(y,2,axis=0)


def execute(data,kind,mask,params):
    a,b,c = data
    return stream(a,b,lambda t,idx:c[idx,t],kind,mask,params)


def develop():
    data,y = read(100000),labels(100000)
    configs,scores = {},{}
    def loss(k,mask,p):
        log = execute(data,k,mask,p)
        bad = log['pred']!=y
        return int((bad&log['release']).sum()),int(bad.sum())
    for k in ROUTERS:
        grid = [dict(q=q,r=r,jump=.82,strength=.7) for q in (3.5,4.5,5.5) for r in (2.,3.,4.)]
        base = min(grid,key=lambda p:loss(k,'',p))
        options = [dict(base,jump=j,strength=s) for j in (.55,.85,1.2) for s in (.55,.9)]
        chosen = min(options,key=lambda p:loss(k,'qwr',p))
        configs[k] = chosen
        for mask in ['','qwr']:
            scores[k+'_'+mask] = loss(k,mask,chosen)
    best = min([name for name in scores if not name.startswith('rnn')],key=scores.get)
    output = dict(params=configs,dev=scores,rule=best)
    (ROOT/'config.json').write_text(json.dumps(output,indent=2)+'\n')
    print(output)
    return output


def candidates(config):
    for k in ROUTERS+['no_state']:
        p = config['params']['rnn' if k=='no_state' else k]
        for mask in (['','qwr','q','w','r','qw','qr','wr'] if k=='rnn' else ['','qwr']):
            yield k+'_'+mask,k,mask,p


def interval(delta):
    ix = np.random.default_rng(121).integers(len(delta),size=(10000,len(delta)))
    return np.percentile(delta[ix].mean(1)/32,[1.25,98.75]).tolist()


def score(start,config,methods,tag,target='rnn_qwr'):
    data = read(start)
    results,errors = {},{}
    with (ROOT/f'{tag}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        keys = ['query','release','pred','state','trusted','forced_q','forced_k','gap','fit','innovation']
        writer.writerow(['episode','branch','step','method','truth',*keys])
        for name,k,mask,p in methods:
            log = execute(data,k,mask,p)
            # Truth and scheduled events are only consumed by scoring.
            y = labels(start)
            with np.load(ROOT/f'events{start}.npz') as events:
                changes = events['changes']
            q,keep,state = [log[s] for s in ['query','release','state']]
            assert (q.reshape(-1,10).sum(1)==5).all()
            assert (keep.reshape(-1,10).sum(1)==8).all()
            for i,(first,*_) in enumerate(changes):
                assert all(np.array_equal(v[2*i,:first],v[2*i+1,:first]) for v in log.values())
            wrong = log['pred']!=y
            errors[name] = (wrong&keep).sum(1)
            results[name] = {}
            for offset,label in enumerate(['control','multi']):
                ix = slice(offset,None,2)
                s = state[ix]
                stats = results[name][label] = dict(wrong=int(errors[name][ix].sum()),
                    total=int(wrong[ix].sum()),queries=int(q[ix].sum()),released=int(keep[ix].sum()),
                    force_q=int(log['forced_q'][ix].sum()),force_release=int(log['forced_k'][ix].sum()),
                    alerts=int((s==1).sum()),alert_episodes=int((s==1).any(1).sum()),
                    commits=int((s==2).sum()),restores=int((s==3).sum()))
                if offset:
                    stats['hits'] = [sum(int((s[i,t:t+2]==event).any())
                        for i,t in enumerate(changes[:,j])) for j,event in enumerate([1,3,1,1,3])]
            for i,t in np.ndindex(y.shape):
                writer.writerow([i//2,i%2,t,name,y[i,t],*[int(log[key][i,t]) if j<7
                    else round(float(log[key][i,t]),6) for j,key in enumerate(keys)]])
    for name in results:
        for offset,label in enumerate(['control','multi']):
            results[name][label]['ci'] = interval((errors[name]-errors[target])[offset::2])
    (ROOT/f'{tag}.json').write_text(json.dumps(results,indent=2)+'\n')
    print(tag,config['rule'],[(name,d['multi']['wrong'],d['multi']['total'],d['control']['wrong'])
                              for name,d in results.items()])
    return results


if __name__=='__main__':
    config = develop()
    for start in [102000,105000]:
        score(start,config,candidates(config),str(start))
