"""Reuse B45.1 data for all choices. Never inspect the new T or W test carriers."""
import json
import numpy as np

from b451_grid import FOLDS, file as old_file
from b451_policy import collect
from b451_fit import train
from b451_guard import components,true_scores,scores
from b452_grid import ROOT,PREV,IND
from b452_policy import center,bundle,BRANCHES,GRID,GATES,RATIOS,decode


def old(domain):
    parts = []
    for j in range(FOLDS[domain]):
        with np.load(old_file(domain,j)) as f:
            parts.append((f['restored'],f['truth']))
    return tuple(map(np.concatenate,zip(*parts)))


def paired(x):
    exterior = np.repeat(x[:,:10],2,axis=0)
    return np.concatenate([exterior,x[:,IND[10:]].reshape(-1,2,3,2)],axis=1)


def fit():
    t,y = old('train')
    g,w = old('guard')
    cache = collect(center(t))
    centered,_ = train(cache,y)
    raw = true_scores(components(cache,centered),y)
    scale = {k:np.quantile(v,.975,method='higher') for k,v in raw.items()}
    cal = scores(components(collect(center(g)),centered),scale)
    cut = np.sort(true_scores(cal,w)['learned_abs'])[190]
    centered.update(learn_scale=scale['learned'],energy_scale=scale['absolute'],cut=cut)
    with np.load(PREV/'frozen.npz') as f:
        original = dict(f)
    params = json.loads((PREV/'guard.json').read_text(encoding='utf8'))
    original.update(learn_scale=params['denom']['learned'],energy_scale=params['denom']['absolute'],
                    cut=params['cut']['learned_abs'])
    cfg = dict(raw=original,centered=centered)
    store = bundle(paired(t),cfg)
    norm = {k:np.quantile(store[k]['energy'],.95,axis=0,method='higher') for k in BRANCHES}
    for k in BRANCHES:
        np.savez_compressed(ROOT/(k+'.npz'),**cfg[k],norm=norm[k])
    return cfg,norm


def stacked(obs,cfg):
    batches = [bundle(obs[j:j+96],cfg) for j in range(0,len(obs),96)]
    return {k:{name:np.concatenate([b[k][name] for b in batches]) for name in batches[0][k]}
            for k in BRANCHES}


def load():
    cfg = {}
    for k in BRANCHES:
        with np.load(ROOT/(k+'.npz')) as f:
            cfg[k] = dict(f)
    norm = {k:cfg[k]['norm'] for k in BRANCHES}
    meta = json.loads((ROOT/'frozen.json').read_text(encoding='utf8'))
    return cfg,norm,meta


def describe(i):
    k,r,g = GRID[i]
    return dict(branch=k,selector_ratio=RATIOS[r],gate=GATES[g][0],level=GATES[g][1])


def main():
    cfg,norm = fit()
    errors = np.zeros((2,len(GRID),3),dtype=int)
    persistent = np.zeros_like(errors)
    for d,domain in enumerate('TJH'):
        a,y = old(domain)
        z = stacked(paired(a),cfg)
        # Demonstrate exact replay of prior raw branch decisions.
        with np.load(PREV/(domain+'.npz')) as f,np.load(PREV/f'guard_{domain}.npz') as mask:
            np.testing.assert_array_equal(z['raw']['net'][:,2],f['learned'][:,:,7].argmin(2).ravel())
            np.testing.assert_array_equal(z['raw']['union'],mask['learned_abs'][:,:,[1,4]].any(2).reshape(-1,6))
        for i in range(len(GRID)):
            classic,learned,_ = decode(z,norm,i)
            for j,guess in enumerate((classic,learned)):
                missed = guess.reshape(-1,2)!=y[:,None]
                errors[j,i,d] = missed.sum()
                persistent[j,i,d] = missed.all(1).sum()
    take = []
    for j in range(2):
        i = min(range(len(GRID)),key=lambda idx:(errors[j,idx].sum(),errors[j,idx].max(),
                                                  persistent[j,idx].sum(),idx))
        take.append(i)
    np.savez_compressed(ROOT/'development.npz',errors=errors,persistent=persistent)
    obj = dict(candidates=len(GRID),domains='TJH',dp_index=take[0],model_index=take[1],
               dp=describe(take[0]),model=describe(take[1]),
               dp_errors=errors[0,take[0]].tolist(),model_errors=errors[1,take[1]].tolist(),
               matched_errors=errors[0,take[1]].tolist(),grid=[describe(i) for i in range(len(GRID))])
    (ROOT/'frozen.json').write_text(json.dumps(obj,indent=1)+'\n',encoding='utf8')
    print({k:v for k,v in obj.items() if k!='grid'})


if __name__=='__main__':
    main()
