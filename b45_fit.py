"""B45 train and lock from development only. No external ML framework needed."""
import json
import numpy as np
from b45_grid import ROOT, PAIRS, TICKS, GRID, file, indices, choice
from b45_policy import RATIOS, NETWORKS, all_pairs,features,estimators


def train(x,y,seed):
    """Full-batch Adam, fixed 1200 steps. 5 → 12 tanh → 2. 98 parameters."""
    rng = np.random.default_rng(seed)
    params = [rng.normal(0,.2,(5,12)),np.zeros(12),rng.normal(0,.2,(12,2)),np.zeros(2)]
    m = [np.zeros_like(u) for u in params]
    v = [u.copy() for u in m]
    for step in range(1,1201):
        a,b,w,q = params
        hidden = np.tanh(x@a+b)
        diff = (hidden@w+q-y)/len(x)
        g = (diff@w.T)*(1-hidden**2)
        for k,grad in enumerate((x.T@g,g.sum(0),hidden.T@diff,diff.sum(0))):
            m[k] = .9*m[k]+.1*grad
            v[k] = .999*v[k]+.001*grad**2
            params[k] -= .01*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
    return params


def read(domain):
    rows = []
    for j in indices(domain):
        with np.load(file(domain,j)) as f:
            rows.append((f['restored'][f['select'][:,0,:5]], f['motion'][:,6:8]))
    return tuple(map(np.concatenate,zip(*rows)))


def fit():
    pre,y = read('train')
    data = features(pre)
    mu,std,ym,ys = data.mean(0),data.std(0),y.mean(0),y.std(0)
    x = (data-mu)/std
    linear = np.linalg.lstsq(np.column_stack([x,np.ones(len(x))]),y,rcond=None)[0]
    cfg = dict(mu=mu,std=std,ym=ym,ys=ys,linear=linear)
    for n,name in enumerate(NETWORKS):
        for k,w in enumerate(train(x,(y-ym)/ys,4510+n)):
            cfg[name+'_'+str(k)] = w
    a,b = read('cal')
    stats = {}
    for k,est in estimators(a,cfg).items():
        err = abs(est-b).max(1)
        # Simultaneous absolute timing residual on the larger of the two deviations.
        rad = np.sort(err)[int(np.ceil(.95*(len(err)+1)))-1]
        cfg['rad_'+k] = rad
        stats[k] = dict(mean_max_residual=float(err.mean()),radius=float(rad),
                        mean_grid_error=float(abs(GRID[PAIRS[choice(est)]]-b).max(1).mean()))
    return cfg,stats


def main():
    cfg,cal = fit()
    counts = {}
    for j in indices('train'):
        with np.load(file('train',j)) as f:
            inputs = f['restored'][f['select']].reshape(-1,36,3,2)
            truth = f['truth'].reshape(-1,1,1)
            for k,y in all_pairs(inputs,RATIOS).items():
                counts[k] = counts.get(k,0)+(y!=truth).sum((0,1))
    grid = np.array([counts[f'dp_{r:g}'] for r in RATIOS])
    a,b = np.unravel_index(grid.argmin(),grid.shape)
    cfg.update(ratio=RATIOS[a],fixed_dp=b,fixed_spread=counts['spread'].argmin())
    np.savez_compressed(ROOT/'weights.npz',**cfg)
    data = dict(development=320,calibration=100,cal=cal,ratio=cfg['ratio'],
                fixed_dp=TICKS[PAIRS[b]].tolist(),fixed_spread=TICKS[PAIRS[cfg['fixed_spread']]].tolist())
    print(json.dumps(data,indent=1))
    data.update(errors={k:v.tolist() for k,v in counts.items()})
    (ROOT/'development.json').write_text(json.dumps(data,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
