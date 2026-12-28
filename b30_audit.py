"""Post hoc sensor and interaction checks, separate from the frozen probe panel."""
import json
import numpy as np
from b30_eval import read,TEST,ROOT,N,R,M,center,SEEDS


def analyze():
    y,twin,a,pre,hits = read()
    masks = dict(all=np.ones(M,bool),distinct=~twin,twins=twin)
    i = np.arange(M)
    light = hits[:,:,:4]
    rate = light.mean(0)
    planned = rate[i,a]
    more = []
    for s in TEST:
        with np.load(ROOT/f'combined{s}.npz') as f:
            more.append(f['out'].argmax(-1))
    extra = (np.concatenate(more,1)==y[:,None]).mean(0)
    np.testing.assert_array_equal(extra[:,0],planned)
    # For interventions, separate fixing failures from destroying correct matches.
    outcomes = {}
    draws = np.random.default_rng(30).integers(20,size=(3,10000,20))
    def interval(z):
        samples = np.mean([part[ix].mean(1) for part,ix in zip(z.reshape(3,20,30).mean(2),draws)],0)
        return [z.mean(),*np.percentile(samples,[1.25,98.75]).tolist()]
    for j,name in enumerate(('translate','baseline','time'),1):
        delta = extra[:,j]-planned
        control = hits[:,:,4+j].mean(0)-hits[:,:,4].mean(0)
        outcomes[name] = dict(success=extra[:,j].mean(),change=interval(delta),
                              interaction=interval(delta-control),by_domain=delta.reshape(3,N).mean(1).tolist(),
                              distinct=delta[~twin].mean(),twin=delta[twin].mean())
    preds = []
    for seed in SEEDS:
        with np.load(ROOT/f'full{seed}.npz') as f:
            preds.append(f['pred'])
            params = int(f['params'])
    full = np.mean([rate[i,p.argmax(1)] for p in preds],0)
    raw = dict(params=params,success=full.mean(),minus_planned=interval(full-planned),
               centered_mse=np.mean([(center(p-rate)**2).mean() for p in preds]))
    checks = [v for s in TEST for v in json.loads((ROOT/f'perm{s}.json').read_text())]
    counts = {str(t):[v['unique'] for v in checks if v['twin']==t] for t in (True,False)}
    stats = {}
    for name,m in masks.items():
        first,second = light[:2,m].mean(0),light[2:,m].mean(0)
        var = np.mean(center(rate[m])**2)
        signal = np.mean(center(first)*center(second))
        stats[name] = dict(repeatable_fraction=signal/var,
                           largest_observed_gap=(rate[m].max(1)-rate[m].min(1)).mean())
    report = dict(combined=outcomes,full=raw,permutations=counts,diagnostics=stats)
    (ROOT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    analyze()
