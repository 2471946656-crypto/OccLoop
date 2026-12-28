"""Paired evidence for the two-shutter reliability and point-prediction tests."""
import json
import numpy as np
from b45_score import sign_p
from b451_grid import BASE,FOLDS,PAIRS,P,EPS,design,file
from b451_policy import METHODS,collect,infer,calibrate,decisions

DOMAINS = 'TJHS'


def within(f):
    # Evaluator only. True center coordinates at the midpoint of each shutter.
    c,x = f['restored'],f['actual']
    err = np.linalg.norm(c[:,:,None]-x[:,:,P],axis=-1).max(-1).min(-1)
    edges = (err[:,4:6]<=EPS).all(1)
    ok = (err[:,10:].reshape(len(x),2,6)<=EPS)
    return edges[:,None,None]&ok[:,:,PAIRS].all(-1)


def run(name,cfg,lock):
    rows = []
    for j in range(FOLDS[name]):
        with np.load(file(name,j)) as f:
            for k in ('seed','keep'):
                np.testing.assert_array_equal(lock[name+'_'+k][j],f[k])
            raw = infer(collect(f['restored']),cfg)
            raw.update(truth=f['truth'],seed=f['seed'],keep=f['keep'],uncertain=f['uncertain'],
                       side=f['side'],within=within(f))
            rows.append(raw)
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    assert data['keep'].sum()==360
    np.savez_compressed(BASE/f'{name}.npz',**data)
    return data


def excluded(sets,y):
    return ~np.take_along_axis(sets,y[:,None,None,None],axis=-1)[...,0]


def set_counts(sets,y):
    miss = excluded(sets,y)
    card = sets.sum(3)
    single = card==1
    return dict(total=int(card.size),excluded=int(miss.sum()),carriers=int(miss.any((1,2)).sum()),
                single=int(single.sum()),false_single=int((single&miss).sum()),
                empty=int((card==0).sum()),mean_size=float(card.mean()),
                histogram=np.bincount(card.ravel(),minlength=7).tolist())


def point_counts(pred,baseline,y):
    miss = pred!=y[:,None,None]
    old = baseline!=y[:,None,None]
    return dict(total=int(miss.size),errors=int(miss.sum()),persistent=int(miss.all(1).sum()),
                changes=int((pred!=baseline).sum()),rescues=int((old&~miss).sum()),
                harms=int((~old&miss).sum()),missing=int((pred<0).sum()))


def report(z,cfg):
    y = z['truth']
    result = dict(carriers=len(y),anchor_warnings=int(z['uncertain'].sum()))
    def pick(m):
        return np.where(z['valid'][:,:,7:],z[m][:,:,7:].argmin(-1),-1)
    initial = pick('dp')
    for m in METHODS:
        sets = decisions(z,m,cfg)
        union = sets['union']
        forced = pick(m)
        corrected = np.where(union.sum(-1)==1,union.argmax(-1),initial)
        counts = {}
        for mode,options in [('primary',slice(0,1)),('menu',slice(None))]:
            partial = {k:set_counts(v[:,:,options],y) for k,v in sets.items()}
            partial.update(forced=point_counts(forced[:,:,options],initial[:,:,options],y),
                           corrected=point_counts(corrected[:,:,options],initial[:,:,options],y))
            counts[mode] = partial
        counts['pieces'] = {k:int((v>cfg[k]).sum()) for k,v in calibrate(z,y).items()
                            if k.startswith(m+'_')}
        result[m] = counts
    # Deterministic conditional filter and separate audit of its premise.
    feasible = (z['radius'][:,:,7:]<=1.+1e-10)|~z['valid'][:,:,7:,None]
    miss = excluded(feasible,y)
    assert not np.any(miss&z['within'])
    result.update(deterministic=set_counts(feasible,y),premise_true=int(z['within'].sum()),
                  premise_failures=int((miss&z['within']).sum()))
    return result


def compare(z,cfg):
    sets = decisions(z,'dp',cfg)
    a,b = (excluded(sets[m],z['truth']).any((1,2)) for m in ('union','joint'))
    diff = a.astype(int)-b.astype(int)
    rng = np.random.default_rng(45106)
    avg = np.concatenate([rng.choice(diff,(1000,len(a))).mean(1) for _ in range(20)])
    singles = int((sets['union'][:,:,0].sum(2)==1).sum())
    return dict(carriers=len(a),union_exclusions=int(a.sum()),joint_exclusions=int(b.sum()),
          saved=int((b&~a).sum()),lost=int((a&~b).sum()),diff_pp=float(diff.mean()*100),
          ci95_pp=np.quantile(avg*100,[.025,.975]).tolist(),p=sign_p(diff),
          primary_singletons=singles,passes=bool(singles>=.25*len(a)*2 and a.sum()<b.sum() and sign_p(diff)<.05))


def verify(data,cfg):
    t,h = data['T'],data['H']
    for d in 'JH':
        for k in ('truth','seed','keep','uncertain'):
            np.testing.assert_array_equal(t[k],data[d][k])
    checks = {}
    for m in METHODS:
        corrupted_union = decisions(h,m,cfg)['union']
        bad = excluded(corrupted_union,t['truth']).any((1,2))
        clean = calibrate(t,t['truth'])[m+'_single']>cfg[m+'_single']
        unaffected = 1+np.arange(6)[None,:]//3
        covered = ((unaffected-1)!=t['side'][:,None])[:,None,:,None]
        delta = abs(t[m][:,:,1:7]-h[m][:,:,1:7])
        assert (delta*covered).max()<1.e-9
        assert not (bad&~clean).any()
        checks[m] = dict(clean_single_misses=int(clean.sum()),attacked_union_misses=int(bad.sum()),
                         violations=int((bad&~clean).sum()))
    return checks


def released(z):
    return {k:v[z['keep']] for k,v in z.items()}


def main():
    lock = design()
    with np.load(BASE/'design.npz') as design_file,np.load(BASE/'frozen.npz') as params:
        cfg = dict(params)
        for k,v in lock.items():
            np.testing.assert_array_equal(v,design_file[k])
    banks = {}
    stats = {}
    for d in DOMAINS:
        banks[d] = z = run(d,cfg,lock)
        stats[d] = dict(released=report(released(z),cfg),all=report(z,cfg))
        print(d,'scored',flush=True)
    stats['pathwise'] = verify(banks,cfg)
    stats['primary'] = compare(released(banks['H']),cfg)
    print(stats['primary'])
    (BASE/'results.json').write_text(json.dumps(stats,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
