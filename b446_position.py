"""Post-test sensitivity to exact anonymous positions, with frozen weights and no image changes."""
from functools import lru_cache
import json
import sys
from pathlib import Path
import numpy as np
from b446_bank import OUT, TIMES, P, SUITES, ALL, file, generator

sys.path.insert(0, str((Path(__file__).parent/'b44/edge').resolve()))
from occ_axis import OccLoopAxis, evidence

ROOT = OUT/'position'
CONDITIONS = ('observed','outside','inside','all','now','past')
# Four unique observation bundles. Last two rows cross the first and fourth states.
CURRENT = np.array([0,1,2,3,3,0])
HISTORY = np.array([0,1,2,3,0,3])


def anonymous(positions):
    order = np.lexsort((positions[...,1],positions[...,0]),axis=-1)
    return np.take_along_axis(positions,order[...,None],axis=-2)


def inputs(j):
    fn = generator(j)[1]
    with np.load(file(j),allow_pickle=False) as f:
        observed = f['restored'][:,:12]
        raw = np.stack([fn(TIMES[:12],p,P[y]) for p,y in zip(f['params'],f['truth'])])
    # The simulation needs the hidden permutation to generate the original trajectory.
    # Destroy all index correspondences before constructing the evidence arrays.
    exact = anonymous(raw)
    assert observed.shape==exact.shape==(80,12,3,2)
    assert np.isfinite(observed).all()
    outside,inside = observed.copy(),observed.copy()
    outside[:,:10] = exact[:,:10]
    inside[:,10:] = exact[:,10:]
    return np.stack([observed,outside,inside,exact])


def predict(c):
    q = evidence(c.reshape(-1,12,3,2))
    data = [v.reshape(4,80,*v.shape[1:]) for v in q]
    net = OccLoopAxis(len(CURRENT))
    out = dict(axis=[],anisodp=[],offers=[])
    for t in range(80):
        # Copy the appropriate pre-job states. The two mixed rows are overwritten
        # at the next step and cannot feed the four independent histories.
        net.state = net.state[HISTORY].copy()
        trial = net.step_scores(*(x[CURRENT,t] for x in data))
        assert trial['valid'].all()
        for k,field in [('axis','class_id'),('anisodp','initial'),('offers','offers')]:
            out[k].append(trial[field])
    return {k:np.stack(v,axis=1).astype(bool if k=='offers' else np.int8)
            for k,v in out.items()}


def assemble(rows):
    d = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    with np.load(OUT/'stable.npz',allow_pickle=False) as f:
        for k in ('truth','common','seed'):
            d[k] = f[k]
        for k in ('axis','anisodp','offers'):
            np.testing.assert_array_equal(d[k][:,0],f[k][:,:,0])
        model,dp,y = f['axis'],f['anisodp'],d['truth'][:,:,None]
        d['persistent'] = (model!=y).all(2)
        d['four_harms'] = d['persistent']&(dp==y).all(2)
    d['condition'] = np.array(CONDITIONS)
    for k in ('anisodp','offers'):
        np.testing.assert_array_equal(d[k][:,CURRENT],d[k])
    np.testing.assert_array_equal(d['axis'][:,4,0],d['axis'][:,3,0])
    np.testing.assert_array_equal(d['axis'][:,5,0],d['axis'][:,0,0])
    return d


@lru_cache(maxsize=4)
def draws(n,groups):
    width = n//groups
    assert width*groups==n
    rng = np.random.default_rng(440001)
    return np.column_stack([rng.integers(0,width,(10000,width))+g*width for g in range(groups)])


def interval(delta,groups):
    distribution = delta[draws(len(delta),groups)].sum(1)
    return [int(delta.sum()),*np.percentile(distribution,[1.25,98.75]).tolist()]


def report(d,ids,groups):
    keep,y = d['common'][ids],d['truth'][ids]
    axis,dp = d['axis'][ids],d['anisodp'][ids]
    offers = d['offers'][ids]
    base = axis[:,0]!=y
    persistent,four_harms = d['persistent'][ids],d['four_harms'][ids]

    def number(mask):
        return int(np.count_nonzero(mask&keep))

    result = dict(released=int(keep.sum()),persistent=number(persistent),four_harms=number(four_harms))
    for i,name in enumerate(CONDITIONS):
        err,initial = axis[:,i]!=y,dp[:,i]!=y
        offered = np.take_along_axis(offers[:,i],y[...,None],axis=2)[...,0]
        assert np.all(offered|err)
        assert np.all(offered|initial)
        change = (base.astype(int)-err)*keep
        result[name] = dict(errors=number(err),dp_errors=number(initial),
                            lost=number(~base&err),gained=number(base&~err),
                            saved=interval(change.sum(1),groups),
                            still_wrong=number(persistent&err),
                            four_harm_still_wrong=number(four_harms&err),
                            four_harm_still_harmed=number(four_harms&err&~initial),
                            unavailable=number(~offered),available_but_wrong=number(err&offered),
                            rescued=number(initial&~err),harmed=number(~initial&err),
                            net_vs_dp=interval(((initial.astype(int)-err)*keep).sum(1),groups))
    return result


def stats(d):
    summary = {}
    for tag,ids,names in SUITES:
        summary[tag] = report(d,ids,4)
        for key,part in zip(names,np.split(np.asarray(ids),4)):
            summary[key] = report(d,part,1)
    return summary


if __name__=='__main__':
    results = []
    for j in ALL:
        results.append(predict(inputs(j)))
        if (j+1)%16==0:
            print('replayed',j+1,flush=True)
    d = assemble(results)
    summary = stats(d)
    ROOT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(ROOT/'decisions.npz',**d)
    (ROOT/'results.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    for k,row in summary.items():
        print(k,row['released'],row['persistent'],[row[c]['errors'] for c in CONDITIONS],
              row['all']['still_wrong'],row['all']['dp_errors'])
