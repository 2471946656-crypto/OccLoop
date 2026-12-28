"""Fixed B45.13 score, paired group statistics and identity exclusion audit."""
import math
import json
import numpy as np
from b4513_grid import (ROOT,NOMINAL,CASES,SPLITS,ERROR,save,digest,npz)
from b4513_motion import SCREENS, candidates, exit_mask, FEATURES
from b4513_rank import rank,BASE
from b4513_data import load,available

SETS = dict(primary=(0,1,2,3),stale=(4,5,6),seven=tuple(range(7)))
PRIMARY = 'rank_full'
BASELINES = ('dp_speed','matched_full')


def binomial_upper(k,n,tail=.05/4):
    """Upper inversion on independent groups. One-sided, Bonferroni for four laws."""
    if not 0<=k<=n or not n or not 0<tail<1:
        raise ValueError('Invalid binomial input')
    if k==n:
        return 1.
    if k==0:
        return -math.expm1(math.log(tail)/n)
    logc = np.array([math.log(math.comb(n,j)) for j in range(k+1)])
    j = np.arange(k+1)
    lo,hi = 0.,1.
    for _ in range(56):
        p = (lo+hi)/2
        if not 0<p<1:
            break
        prob = np.exp(logc+j*np.log(p)+(n-j)*np.log1p(-p)).sum()
        if prob>=tail:
            lo = p
        else:
            hi = p
    return hi


def signed_p(diff):
    """Conditional sign flips. Weight each nonzero carrier by its discordance count."""
    freq = np.array([1.])
    for step in np.abs(np.asarray(diff,int)).ravel():
        if step:
            next_ = np.zeros(len(freq)+2*step)
            next_[:len(freq)] += .5*freq
            next_[2*step:] += .5*freq
            freq = next_
    observed = abs(int(np.sum(diff)))
    if observed==0:
        return 1.
    distance = np.abs(np.arange(len(freq))-len(freq)//2)
    return float(min(1.,freq[distance>=observed].sum()))


def paired(x,y,seed):
    """Inputs are Boolean errors [family,carrier,condition]. Positive means fewer errors."""
    change = x.astype(int)-y.astype(int)
    diff = change.sum(2)
    m = x.shape[2]
    rng = np.random.default_rng(seed)
    draws = np.zeros(20000)
    for family in diff:
        levels,n = np.unique(family,return_counts=True)
        draws += rng.multinomial(len(family),n/len(family),len(draws))@levels
    xany,yany = x.any(2),y.any(2)
    return dict(n=int(x.size),groups=int(diff.size),reference=int(x.sum()),proposal=int(y.sum()),
                helped=int((x&~y).sum()),harmed=int((~x&y).sum()),net=int(diff.sum()),
                group_helped=int((xany&~yany).sum()),group_harmed=int((~xany&yany).sum()),
                positive_groups=int((diff>0).sum()),negative_groups=int((diff<0).sum()),
                hist=np.bincount(diff.ravel()+m,minlength=2*m+1).tolist(),
                delta_points=float(100*diff.sum()/x.size),
                ci_points=np.percentile(100*draws/x.size,[2.5,97.5]).tolist(),
                p=signed_p(diff))


def store_decisions(a,model):
    answers,routes = rank(a,model)
    masks = {name:exit_mask(candidates(a['cuts'],name),available(a)) for name in SCREENS}
    data = dict(**a,answers=np.column_stack(list(answers.values())),
                routes=np.column_stack(list(routes.values())),
                masks=np.column_stack(list(masks.values())))
    meta = dict(methods=list(answers),routed=list(routes),screens=list(masks))
    return {k:v.reshape(-1,7,*v.shape[1:]) for k,v in data.items()},meta


def flags(y,answer):
    return (answer!=y[...,None])|(y[...,None]<0)


def summary(d,meta):
    y = d['truth']
    err = flags(y,d['answers'])
    base = err[:,:,meta['methods'].index('dp_speed')]
    full = err[:,:,meta['methods'].index('matched_full')]
    methods = {}
    for i,key in enumerate(meta['methods']):
        e = err[:,:,i]
        methods[key] = dict(failures=int(e.sum()),by_case=e.sum(0).tolist(),
                            affected=int(e.any(1).sum()),every=int(e.all(1).sum()),
                            missing=int((d['answers'][:,:,i]<0).sum()),
                            helped_vs_speed=int((base&~e).sum()),harmed_vs_speed=int((e&~base).sum()),
                            helped_vs_matched=int((full&~e).sum()),harmed_vs_matched=int((e&~full).sum()))
    valid = available(d)
    ref = d['reference']
    quality = valid&(d['max_error']<=ERROR)&~d['tied']&~d['lost']
    masks = {}
    for i,name in enumerate(meta['screens']):
        z = d['masks'][:,:,i]
        use = candidates(d['cuts'],name)
        one = (z==1)|(z==2)
        correct = one&(z==y+1)&(y>=0)
        bad = one&(z!=y+1)&(y>=0)
        discarded = ((z==0)|bad)&(y>=0)
        speed = d['masks'][:,:,0]
        before = ((speed==1)|(speed==2))&(speed==y+1)&(y>=0)
        required = [0]
        if SCREENS[name]&2:
            required += [1]
        if SCREENS[name]&4:
            required += [2]
        if SCREENS[name]&8:
            required += [3,4]
        qualified = quality & d['limits'][:,:,required].all(2)
        lost = ref&~use&valid[:,:,None]
        masks[name] = dict(correct=int(correct.sum()),wrong=int(bad.sum()),
                           unscorable_single=int((one&(y<0)).sum()),
                           correct_by_case=correct.sum(0).tolist(),wrong_by_case=bad.sum(0).tolist(),
                           ambiguous=int((z==3).sum()),empty=int((z==0).sum()),missing=int((z==4).sum()),
                           eliminated=int(discarded.sum()),eliminated_groups=int(discarded.any(1).sum()),
                           affected_seeds=d['seed'][discarded.any(1),0].tolist(),
                           added_vs_speed=int((correct&~before).sum()),
                           lost_vs_speed=int((~correct&before).sum()),
                           eligible=int(qualified.sum()),lost_eligible=int((discarded&qualified).sum()),
                           valid_reference_paths=int((ref&qualified[:,:,None]).sum()),
                           lost_valid_paths=int((lost&qualified[:,:,None]).sum()),
                           lost_paths=int(lost.sum()),lost_known_fault_paths=int((lost&d['intended']).sum()),
                           retained_paths=int(use.sum()))
    return dict(groups=len(y),cases=int(y.size),unusable=int((~valid).sum()),
                lost_anchor=int(d['lost'].sum()),ties=int(d['tied'].sum()),
                missing_input=int((~d['valid']|~d['prefix']).sum()),
                prefix_not_unique=int((~d['unique']).sum()),
                bad_localization=int((d['max_error']>ERROR).sum()),
                max_localization=float(np.nanmax(d['max_error'])),
                without_true_path=int((~d['intended'].any(2)).sum()),
                methods=methods,screens=masks)


def evaluate(data,meta):
    out = {}
    for label,idx in [('release',data['keep'][:,0]),('all',np.ones(len(data['keep']),bool))]:
        out[label] = {}
        for q,cols in SETS.items():
            table = {k:v[idx][:,cols] for k,v in data.items() if k not in ('features','routes','order')}
            out[label][q] = summary(table,meta)
    return out


def inference(errors,meta):
    all_stats = {}
    families = dict(nominal=NOMINAL,transfer=('U','X'),shock=('S',),
                    **{law:(law,) for law in NOMINAL})
    for i,(name,laws) in enumerate(families.items()):
        all_stats[name] = {}
        data = np.stack([errors[law] for law in laws])
        for j,(q,which) in enumerate(SETS.items()):
            err = data[:,:,which,:]
            row = {}
            # The first two comparisons on nominal/primary are confirmatory.
            for k,(tag,ref,proposed) in enumerate([
                    ('speed_rank','dp_speed','rank_full'),
                    ('matched_rank','matched_full','rank_full'),
                    ('constraints_dp','dp_speed','dp_full'),
                    ('constraints_rank','rank_speed','rank_full'),
                    ('protection','rank_clear','rank_full'),
                    ('legacy','trim_dp','rank_full')]):
                row[tag] = paired(err[:,:,:,meta['methods'].index(ref)],
                                  err[:,:,:,meta['methods'].index(proposed)],
                                  [451305,i,j,k])
            all_stats[name][q] = row
    return all_stats


def gates(studies,stats):
    tests = {}
    for tag in ('speed_rank','matched_rank'):
        v = stats['nominal']['primary'][tag]
        tests[tag] = bool(v['net']>0 and v['p']<.025)
    safety = {}
    for law in (*NOMINAL,'S'):
        t = studies[law]['release']['seven']
        safety[law] = {}
        for name in ('speed','clear','full'):
            z = t['screens'][name]
            upper = binomial_upper(z['eliminated_groups'],t['groups'],.05/4 if law in NOMINAL else .05)
            passed = bool(upper<.01 and z['eliminated']==0 and z['wrong']==0
                          and z['lost_valid_paths']==0 and z['eligible']==t['cases']
                          and not t['without_true_path'] and not t['unusable'])
            safety[law][name] = dict(eliminated_groups=z['eliminated_groups'],groups=t['groups'],
                                     upper_rate=upper,passed=passed)
    ok = all(safety[law]['full']['passed'] for law in NOMINAL)
    return dict(efficacy=tests,efficacy_passed=all(tests.values()),safety=safety,
                nominal_safety_passed=ok,both_passed=bool(ok and all(tests.values())))


def main():
    model = json.loads((ROOT/'model.json').read_text(encoding='utf-8'))
    for name,value in model['sha256'].items():
        if digest(ROOT/name)!=value:
            raise ValueError('Development inputs changed',name)
    studies,errors = {},{}
    meta = None
    for law in SPLITS['test']:
        data,labels = store_decisions(load('test',law),model)
        if meta and meta!=labels:
            raise ValueError('Inconsistent columns')
        meta = labels
        npz(ROOT/f'{law}.npz',**data)
        studies[law] = evaluate(data,meta)
        err = flags(data['truth'],data['answers'])
        errors[law] = err[data['keep'][:,0]]
        table = studies[law]['release']['primary']
        print(law,{k:table['methods'][k]['failures'] for k in (*BASELINES,PRIMARY)},flush=True)
        del data
    stats = inference(errors,meta)
    results = dict(**meta,cases=CASES,subsets=SETS,features=FEATURES,
                   model=digest(ROOT/'model.json'),gates=gates(studies,stats),
                   paired=stats,studies=studies)
    save(ROOT/'results.json',results)
    print(results['gates'])


if __name__=='__main__':
    main()
