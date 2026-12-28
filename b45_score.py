"""Score the four frozen test domains and keep all policy decisions, including failures."""
import json
import numpy as np
from b45_grid import ROOT, file, indices, design, choice, GRID, PAIRS, TICKS
from b45_policy import timing, estimators, all_pairs, DYNAMIC
from b45_bounds import data_bounds, envelope, integrated_cap

DOMAINS = 'ABCD'
TESTS = [('nominal','fixed_spread','spread'),('net','nominal','spread'),
         ('net','linear','spread'),('nominal','fixed_dp','dp')]


def block(f,cfg):
    obs = f['restored'][f['select']]
    pre = obs[:,0,:5]
    assert np.array_equal(obs[:,:,:5],np.repeat(pre[:,None],4,1),equal_nan=True)
    actions = timing(pre,cfg)
    estimated = estimators(pre,cfg)
    out = {k:arr for k,arr in actions.items()}
    pred = all_pairs(obs.reshape(-1,36,3,2),[float(cfg['ratio']),1.])
    names = {f"dp_{float(cfg['ratio']):g}":'dp','dp_1':'isotropic'}
    for k,v in pred.items():
        out[names.get(k,k)] = v.reshape(len(obs),4,2,len(PAIRS))
    out.update(seed=f['seed'],keep=f['keep'],truth=f['truth'])
    # No policy is called below this line.
    centers = f['motion'][:,6:8]
    out.update(data_bounds(f))
    out['clock'] = choice(centers)
    for k in DYNAMIC:
        err = abs(estimated[k]-centers).max(1)
        delta = abs(estimated[k]-GRID[PAIRS[actions[k]]]).max(1)
        rad = float(cfg['rad_'+k])
        out[k+'_err'] = err
        out[k+'_within'] = err<=rad
        out[k+'_flag'] = delta+rad+.046/2<=.35/4
    for method in ('spread','contract','dp','isotropic'):
        ok = out[method]==out['truth'][:,:,None,None]
        if method=='spread':
            assert not np.any(out['cert']&~ok)
        assert np.all(ok.sum(1)<=out['unique'])
    return out


def run(d,cfg,lock):
    rows = []
    for j in indices(d):
        with np.load(file(d,j)) as f:
            np.testing.assert_array_equal(f['seed'],lock[d+'_seed'][j])
            np.testing.assert_array_equal(f['keep'],lock[d+'_keep'][j])
            rows.append(block(f,cfg))
    result = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    assert result['keep'].sum()==216
    np.savez_compressed(ROOT/f'{d}.npz',**result)
    return result


def score(data,action,metric):
    rows = np.arange(len(data['truth']))
    return data[metric][rows,...,data[action]]


def errors(data,action,decoder):
    return score(data,action,decoder)!=data['truth'][:,:,None]


def summary(data):
    names = ['middle','fixed_spread','fixed_dp',*DYNAMIC,'clock']
    decoders = ['spread','contract','dp','isotropic']
    t = data['truth']
    total = t.size*2
    result = dict(carriers=len(t),decisions=total,actions={},decoders={},bounds={})
    for k in names:
        loc = {}
        for dec in decoders:
            wrong = errors(data,k,dec)
            pred = score(data,k,dec)
            loc[dec] = dict(wrong=int(wrong.sum()),persistent=int(wrong.all(2).sum()),
                            changed=int((pred[:,:,0]!=pred[:,:,1]).sum()),missing=int((pred<0).sum()))
        loc.update(support_floor=int((4-score(data,k,'support')).sum()),
                   pixel_floor=int((4-score(data,k,'unique')).sum()),
                   central=int(score(data,k,'central').sum()),cert=int(score(data,k,'cert').sum()),
                   histogram=np.bincount(data[k],minlength=len(PAIRS)).tolist())
        if k in DYNAMIC:
            flag = data[k+'_flag']
            loc.update(mean_max_error=float(data[k+'_err'].mean()),within=int(data[k+'_within'].sum()),
                       flagged=int(flag.sum()),false_flags=int((~score(data,k,'central')[flag]).sum()))
        result['actions'][k] = loc
    for dec in decoders:
        wrong = data[dec]!=t[:,:,None,None]
        by_pair = wrong.sum((0,1,2))
        result['decoders'][dec] = dict(best_fixed=TICKS[PAIRS[by_pair.argmin()]].tolist(),
             best_count=int(by_pair.min()),uniform=float(by_pair.mean()),
             oracle=int(wrong.all(3).sum()),all_counts=by_pair.tolist())
    counts = 4-data['unique']
    result['bounds'] = dict(pair_draws=int(counts.size),
        by_class={str(k):int((data['unique']==k).sum()) for k in (1,2,4)},
        unseen_floor=int((4-data['support']).sum()),byte_floor=int(counts.sum()),
        witnesses=int(data['cert'].sum()),valid_spread_failures=0)
    return result


def sign_p(delta):
    """Exact two-tailed clustered sign randomization under symmetric paired differences."""
    mass = np.array([1.])
    for d in abs(delta).astype(int):
        if d:
            mass = .5*(np.pad(mass,(0,2*d))+np.pad(mass,(2*d,0)))
    return min(1.,float(mass[abs(np.arange(len(mass))-len(mass)//2)>=abs(delta.sum())].sum()))


def compare(data,a,b,decoder,seed):
    wa,wb = (errors(data,k,decoder) for k in (a,b))
    delta = wa.sum((1,2))-wb.sum((1,2))
    rng = np.random.default_rng(seed)
    means = np.concatenate([rng.choice(delta,(1000,len(delta))).mean(1) for _ in range(20)])
    return dict(method=a,reference=b,decoder=decoder,
                error_diff_pp=float(delta.mean()*12.5),
                ci95_pp=np.quantile(means*12.5,[.025,.975]).tolist(),
                rescues=int((wb&~wa).sum()),harms=int((wa&~wb).sum()),
                persistent_delta=int(wa.all(2).sum()-wb.all(2).sum()),
                carrier_wins=int((delta<0).sum()),carrier_losses=int((delta>0).sum()),
                p=sign_p(delta))


def select(data):
    return {k:v[data['keep']] for k,v in data.items()}


def analyze(banks):
    results = dict(envelope=envelope(),independent_clock_max=float(integrated_cap().max()))
    cases = {k:select(v) for k,v in banks.items()}
    for d in DOMAINS:
        results[d] = dict(released=summary(cases[d]),all=summary(banks[d]))
    tests = [compare(cases['C'],*t,seed=4517+j) for j,t in enumerate(TESTS)]
    prev = 0.
    for j,test in enumerate(sorted(tests,key=lambda t:t['p'])):
        prev = min(1.,max(prev,(len(tests)-j)*test['p']))
        test.update(holm=prev)
    results['primary'] = tests
    for k in ('seed','truth','keep',*DYNAMIC):
        np.testing.assert_array_equal(banks['C'][k],banks['D'][k])
    results['descriptive'] = {d:[compare(cases[d],*t,seed=4526+j) for j,t in enumerate(TESTS)]
                              for d in 'ABD'}
    return results


def main():
    lock = design()
    with np.load(ROOT/'design.npz') as f, np.load(ROOT/'weights.npz') as weights:
        for k,v in lock.items():
            np.testing.assert_array_equal(v,f[k])
        cfg = dict(weights)
    banks = {}
    for d in DOMAINS:
        banks[d] = run(d,cfg,lock)
        print('scored',d,flush=True)
    results = analyze(banks)
    (ROOT/'results.json').write_text(json.dumps(results,indent=1)+'\n',encoding='utf8')
    print(json.dumps(results['primary'],indent=1))


if __name__=='__main__':
    main()
