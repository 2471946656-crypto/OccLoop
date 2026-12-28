"""Recount the direction veto and its best possible benefit. Only NumPy is needed."""
from pathlib import Path
from functools import lru_cache
import argparse
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = ('axis','again','third')
FAMILIES = ('field','spread','fork','relay','saturation','asymmetric','yaw','harmonic')


@lru_cache(maxsize=8)
def bootstrap(n,groups):
    assert n%groups==0
    rng = np.random.default_rng(440001)
    size = n//groups
    return np.column_stack([rng.integers(0,size,(10000,size))+j*size for j in range(groups)])


def counts(d,ids,groups=1,rotation=False,first=False):
    use = d['common'][ids,:,None]
    y = d['truth'][ids,:,None]
    def read(k):
        v = d[k][ids]
        return v[:,:,:1] if first else v
    def n(mask):
        return int((mask&use).sum())
    def ci(saving):
        per = (saving*use).sum((1,2))
        if rotation:
            per = per.reshape(4,24).sum(0)
        totals = per[bootstrap(len(per),groups)].sum(1)
        return [int(per.sum()),*np.percentile(totals,[1.25,98.75]).tolist()]
    a = read('anisodp')
    b = read('beta10')
    result = dict(released=int(use.sum()),decisions=n(a>=0),dp_errors=n(a!=y),
                  dp10_errors=n(b!=y),dp_changed=n(a!=read('reverse_anisodp')),
                  dp10_changed=n(b!=read('reverse_beta10')))
    if not first:
        result.update(dp_persistent=n((a!=y).all(2,keepdims=True)),
                      dp10_persistent=n((b!=y).all(2,keepdims=True)))
    for key in SEEDS:
        f,r,g = read(key),read('reverse_'+key),read('guard_'+key)
        np.testing.assert_array_equal(g,np.where(f==r,f,a))
        change = f!=a
        rescues,harms = change&(f==y),change&(a==y)
        veto = change&(r!=f)
        lost = rescues&veto
        saved = harms&veto
        # Oracle may choose only between the initial and the forward assignment
        # and only on vetoable rows. Neither the model nor the guard sees y.
        optimal_error = (f!=y)&~saved
        row = dict(overrides=n(change),rescued=n(rescues),harmed=n(harms),
                   disagreements=n(f!=r),veto=n(veto),blocked_harm=n(saved),
                   blocked_rescue=n(lost),both_wrong_veto=n(veto&~(rescues|harms)),
                   original_errors=n(f!=y),reverse_errors=n(r!=y),guard_errors=n(g!=y),
                   best_possible_errors=n(optimal_error),agreed_harm=n(harms&~veto),
                   veto_net=ci((f!=y).astype(int)-(g!=y)),
                   guard_vs_dp=ci((a!=y).astype(int)-(g!=y)),
                   guard_vs_dp10=ci((b!=y).astype(int)-(g!=y)),
                   upper_vs_dp=ci((a!=y).astype(int)-optimal_error))
        assert row['veto_net'][0]==row['blocked_harm']-row['blocked_rescue']
        assert row['upper_vs_dp'][0]==row['rescued']-row['agreed_harm']
        if not first:
            def every(flag):
                return n(flag.all(2,keepdims=True))
            row.update(persistent=every(f!=y),guard_persistent=every(g!=y),
                       original_four_harms=every(harms),guard_four_harms=every((g!=a)&(a==y)),
                       best_possible_persistent=every(optimal_error))
        result[key] = row
    return result


def collect():
    report = {}
    with np.load(ROOT.parent/'design.npz',allow_pickle=False) as plans:
        for name,n in [('stable',128),('switched',96)]:
            with np.load(ROOT/(name+'.npz'),allow_pickle=False) as f:
                d = {k:f[k] for k in f.files}
            for k in ('common','seed'):
                np.testing.assert_array_equal(d[k],plans[k][:n])
            assert (d['common'].sum(1)==72).all()
            with np.load(ROOT.parent/(name+'.npz'),allow_pickle=False) as src:
                for k in ('truth','seed','common','anisodp','beta10',*SEEDS):
                    np.testing.assert_array_equal(d[k],src[k])
            if name=='stable':
                for key,sl in [('new',slice(96)),('repeat',slice(96,128))]:
                    report[key] = counts(d,sl,4)
                    report[key+'_first'] = counts(d,sl,4,first=True)
                for key,ids in zip(FAMILIES,[*np.split(np.arange(96),4),*np.split(np.arange(96,128),4)]):
                    report[key] = counts(d,ids)
            else:
                report[name] = counts(d,slice(None),rotation=True)
                report[name+'_first'] = counts(d,slice(None),rotation=True,first=True)
    return report


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--record',action='store_true')
    args = cli.parse_args()
    result = collect()
    out = ROOT/'results.json'
    if args.record:
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:
        assert json.loads(out.read_text(encoding='utf-8'))==result
    for k in ('new','repeat','switched'):
        a = result[k]
        print(k,a['dp_errors'],a['dp_changed'],a['dp10_changed'])
        for seed in SEEDS:
            v = a[seed]
            print(seed, v['original_errors'],v['guard_errors'],v['veto_net'],v['upper_vs_dp'])
