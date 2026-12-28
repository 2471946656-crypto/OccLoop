"""Frozen pre-light cohort, retrospective no-switch list and dynamic releases."""
import csv
import json
import numpy as np
import torch
from b23_model import DEV,data
from b27_eval import quota,B
from b29_model import restore,previous,inputs,initial,effect,observations,SEEDS
from b29_bank import ROOT,TEST,CAL,N,R

OLD = ROOT.parent/'b28'
FIELDS = ('wrong','fixed','dynamic','retrospective','persistent','disagreement','switches',
          'gain','net','pred_gain','pred_net','cal_gain','cal_net','se_gain','se_net',
          'se_cal_gain','se_cal_net','common_fixed','common_broken','removed_wrong','added_wrong',
          'fixed_changes','rescues','harms')


@torch.no_grad()
def proposals(d,seed,version):
    a,x = inputs(d,initial(seed))
    model = previous(seed) if version==28 else restore(seed)
    _,_,r,h,g = model.predict(x,a)
    score = (r-h if version==28 else g).clone()
    i = torch.arange(len(a))
    score[i,a] = -torch.inf
    value,b = score.max(1)
    pred = torch.stack([g[i,b],(r-h)[i,b]],1)
    return a.numpy(),b.numpy(),value.numpy(),pred.numpy().astype(float)


def design(x):
    return np.column_stack([np.ones(len(x)),x])


def fit(x,y,scale=1):
    z = design(x)
    ridge = scale*np.diag([0,.25,.25])
    return np.linalg.solve(z.T@z+ridge,z.T@y+ridge[:,1:])


def adjust(x,coef):
    return (design(x)@np.asarray(coef)).clip(-1,1)


def limits(x,n):
    return np.quantile(x,(np.arange(n)+.5)/n).tolist()


def scheduled(d,seed,version,cfg):
    a,b,v,p = proposals(d,seed,version)
    selected,_ = quota(v,cfg[str(version)]['cuts'],3)
    auto = selected&(p[:,0]>=0)&(p[:,1]>.01)
    return a,b,p,selected,auto


def calibrate():
    dev = data(DEV)
    bank = [observations(s) for s in CAL]
    old = json.loads((OLD/'anchors.json').read_text())
    cfg = {'fixed':limits(dev['pre'][:,0].amax(1).numpy(),60)}
    for seed in SEEDS:
        conf = {'28':dict(cuts=old[str(seed)]['net']),
                '29':dict(cuts=limits(proposals(dev,seed,29)[2],60))}
        for version in (28,29):
            rows = []
            for d,out in bank:
                a,b,p,slots,auto = scheduled(d,seed,version,conf)
                mask = auto if version==28 else slots
                n = (out.argmax(-1)==d['y'][:,None]).sum(0).numpy()
                rows.append((p[mask],effect(n,a,b)[mask]))
            x,y = [np.concatenate(v) for v in zip(*rows)]
            conf[str(version)].update(coef=fit(x,y).tolist(),samples=len(x),
                                      predicted=x.sum(0).tolist(),observed=y.sum(0).tolist())
        cfg[str(seed)] = conf
    (ROOT/'calibration.json').write_text(json.dumps(cfg,indent=2)+'\n')
    return cfg


def policy(d,seed,cfg):
    conf = cfg[str(seed)]
    a,b,p,slots,raw = scheduled(d,seed,29,conf)
    c = adjust(p,conf['29']['coef'])
    auto = slots&(c[:,0]>0)&(c[:,1]>=0)
    src,other,prior,sel,veto = scheduled(d,seed,28,conf)
    np.testing.assert_array_equal(a,src)
    old = adjust(prior,conf['28']['coef'])
    plans = dict(base=(b,p,c,np.zeros_like(auto)),b28=(other,prior,old,sel),b28auto=(other,prior,old,veto),
                  exact=(b,p,c,slots),raw=(b,p,c,raw),auto=(b,p,c,auto))


    if 'shared' in cfg:
        shared = adjust(p,cfg['shared'])
        plans['shared'] = (b,p,shared,slots&(shared[:,0]>0)&(shared[:,1]>=0))
    return a,plans


def stats(blocks):
    v = blocks.sum(0)
    v[:6] /= len(blocks)*B
    v[13:17] = v[13:17]/v[6] if v[6] else np.nan
    return {k:float(x) if np.isfinite(x) else None for k,x in zip(FIELDS,v)}


def run(s,cfg):
    d,out = observations(s)
    out = out.numpy()
    y = d['y'].numpy()
    confidence = d['pre'][:,0].amax(1).numpy()
    fixed = quota(confidence,cfg['fixed'],15)[0]
    anchors = json.loads((ROOT.parent/'b25/anchors.json').read_text())
    n = (out.argmax(-1)==y[None,:,None]).sum(0)
    idx = np.arange(N)
    blocks = {}
    with (ROOT/f'{s}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('scene seed method source proposal chosen truth twin fixed raw_gain raw_net cal_gain cal_net n0 n1 n2 n3 g0 g1 g2 g3 release0 release1 release2 release3'.split())
        for seed in SEEDS:
            a,plans = policy(d,seed,cfg)
            anchor = anchors[f'mean{seed}']
            original = out[:,idx,a]
            base_bad = original.argmax(-1)!=y
            cohort = quota(original.max(-1),anchor,15)[0].reshape(R,N)
            for k,(b,p,c,use) in plans.items():
                act = np.where(use,b,a)
                z = out[:,idx,act]
                guess = z.argmax(-1)
                bad = guess!=y
                release = quota(z.max(-1),anchor,15)[0].reshape(R,N)
                common = cohort&release
                observed = effect(n,a,act)
                fail = bad.sum(0)
                v = np.column_stack([bad.mean(0),2*fixed*bad.mean(0),2*(release&bad).mean(0),
                                     2*(cohort&bad).mean(0),fail==4,fail*(4-fail)/6,use,observed,
                                     use[:,None]*p,use[:,None]*c,use[:,None]*(p-observed)**2,
                                     use[:,None]*(c-observed)**2,(common&base_bad&~bad).mean(0),
                                     (common&~base_bad&bad).mean(0),(cohort&~release&base_bad).mean(0),
                                     (~cohort&release&bad).mean(0),fixed&use,
                                     observed[:,1]==1,observed[:,1]==-1])
                blocks.setdefault(k,[]).append(v.reshape(-1,B,len(FIELDS)).sum(1))
                w.writerows(zip(s+idx,[seed]*N,[k]*N,a,b,act,y,d['twins'].int().tolist(),fixed.astype(int),
                                *p.T,*c.T,*n.T,*guess,*release.astype(int)))
    result = {k:np.mean(v,0) for k,v in blocks.items()}
    np.savez(ROOT/f'blocks{s}.npz',**result)
    (ROOT/f'{s}.json').write_text(json.dumps({k:stats(v) for k,v in result.items()},indent=2)+'\n')
    return result


def summarize(results,method="auto",name="summary.json"):
    ix = np.random.default_rng(29).integers(N//B,size=(3,10000,N//B))
    draws,means = {},{}
    for k in results[0]:
        blocks = np.stack([r[k] for r in results])
        means[k] = stats(np.concatenate(blocks))
        draws[k] = sum(a[b].sum(1) for a,b in zip(blocks,ix))
        draws[k][:,:6] /= 3*N
    intervals = {}
    pairs = [('base','auto'),('base','exact'),('b28','exact'),('b28auto','auto'),('raw','auto')]
    if method!='auto':
        pairs.extend([('base',method),('auto',method)])
    for a,b in pairs:
        delta = draws[a]-draws[b]
        intervals[a+'-minus-'+b] = {k:[means[a][k]-means[b][k],*np.percentile(delta[:,j],[1.25,98.75]).tolist()]
                                     for j,k in enumerate(FIELDS[:9])}
    primary = intervals['base-minus-'+method]
    passed = all(primary[k][1]>0 for k in ('wrong','fixed')) and all(primary[k][0]>=0 for k in ('persistent','dynamic'))
    report = dict(metrics=means,intervals=intervals,passed=passed)
    (ROOT/name).write_text(json.dumps(report,indent=2)+'\n')
    print(passed,primary['wrong'],primary['fixed'])


if __name__=='__main__':
    cfg = calibrate()
    summarize([run(s,cfg) for s in TEST])
