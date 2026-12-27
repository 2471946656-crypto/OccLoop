"""Exploratory only: calibrate between environments, paired ranking intervals."""
from pathlib import Path
import json
import numpy as np

ROOT = Path('b24')


def arrays(s):
    with np.load(ROOT/f'cache{s}_0.npz') as f:
        y = f['y']
    hits = []
    for r in range(4):
        with np.load(ROOT/f'cache{s}_{r}.npz') as f:
            hits.append(f['out'][:,0].argmax(-1)==y[:,None])
    count = np.sum(hits,0)
    pairs = count[:,:,None]>count[:,None,:]
    size = pairs.sum((1,2))
    scores = {}
    for k in ('value','rank'):
        rows = []
        for seed in (23,24,25):
            with np.load(ROOT/f'{s}_{k}{seed}.npz') as f:
                g,p = f['gain'],f['prob']
            i = np.arange(len(y))
            a = g.argmax(1)
            n = count[i,a]
            v = p[i,a]
            delta = g[:,:,None]-g[:,None,:]
            win = ((delta>0)+.5*(delta==0))*pairs
            rows.append(np.stack([win.sum((1,2))/size.clip(1),2*v*(1-v),n*(4-n)/6,n==4],1))
        scores[k] = np.stack(rows)
    return size>0,scores


def run():
    data = {s:arrays(s) for s in (260000,261000,262000)}
    output = {}
    for s,(mixed,models) in data.items():
        d = models['rank']
        x = (d-models['value']).mean(0)
        ix = np.random.default_rng(22).integers(20,size=(10000,20))
        def ci(z,w):
            def sums(a):
                return a.reshape(20,30).sum(1)[ix].sum(1)
            return [z.sum()/w.sum(),*np.percentile(sums(z)/sums(w),[1.25,98.75]).tolist()]
        train = np.concatenate([v['rank'] for k,(_,v) in data.items() if k!=s],1)
        scale = train[:,:,2].mean()/train[:,:,1].mean()
        raw,target = d[:,:,1],d[:,:,2]
        scaled = raw*scale
        def mse(z):
            return ((z-target)**2).mean()
        output[s] = dict(pair_gain=ci(x[:,0],mixed),disagreement_gain=ci(x[:,2],np.ones(len(x))),
                         always_correct_gain=ci(x[:,3],np.ones(len(x))),
                         scale=scale,raw=raw.mean(),scaled=scaled.mean(),observed=target.mean(),
                         mse_raw=mse(raw),mse_scaled=mse(scaled),mse_constant=mse(train[:,:,2].mean()))
    (ROOT/'audit.json').write_text(json.dumps(output,indent=2)+'\n')
    return output


if __name__=='__main__':
    for s,v in run().items():
        print(s,{k:np.round(x,5).tolist() for k,x in v.items()})
