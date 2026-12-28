"""Equal-budget and capped B28 matched replay. One switch opportunity per scene."""
import csv
import json
import numpy as np
import torch
from b23_eval import auc
from b23_model import DEV,data
from b27_eval import candidates as b27,quota,B
from b28_model import initial,inputs,restore,SEEDS,load
from b28_bank import ROOT,TEST,N,R

FIELDS = ('switches','opportunities','rescue','harm','net','wrong','persistent','released_wrong',
          'disagreement','same_wrong','any_repair','any_harm','pred_rescue','pred_harm','pred_gain',
          'forced_release','attempt')


@torch.no_grad()
def candidates(d,seed):
    a,x = inputs(d,initial(seed))
    p,c,r,h,g = restore(seed).predict(x,a)
    net = r-h
    src = a.numpy()
    idx = np.arange(len(src))
    options = {}
    for name,score in [('net',net),('rescue',r)]:
        v = score.numpy().copy()
        v[idx,src] = -np.inf
        options[name] = (v.max(1),v.argmax(1))
    return src,options,dict(prior=p.numpy(),conditional=c.numpy(),rescue=r.numpy(),harm=h.numpy(),
                            gain=g.numpy(),source=src)


def calibrate():
    d = data(DEV)
    cuts = {}
    for seed in SEEDS:
        _,choices,_ = candidates(d,seed)
        cuts[str(seed)] = {k:np.quantile(v,(np.arange(60)+.5)/60).tolist() for k,(v,b) in choices.items()}
    (ROOT/'anchors.json').write_text(json.dumps(cuts,indent=2)+'\n')
    return cuts


def plans(d,seed,cuts):
    a,options,p = candidates(d,seed)
    old,_,_,_,maps = b27(d,seed)
    np.testing.assert_array_equal(old.numpy(),a)
    options['b27'] = maps['both']
    anchors = dict(cuts[str(seed)])
    anchors['b27'] = json.loads((ROOT.parent/'b27/anchors.json').read_text())[str(seed)]['both']
    actions = {'base':a}
    for k,(score,b) in options.items():
        slots,_ = quota(score,anchors[k],3)
        actions[k] = np.where(slots,b,a)
    v,b = options['net']
    take = (actions['net']!=a)&(v>.01)&(p['gain'][np.arange(len(a)),b]>=0)
    actions['auto'] = np.where(take,b,a)
    actions['same_slots'] = np.where(take,options['rescue'][1],a)
    return actions,p


def diagnostics(p,n):
    a = p['source']
    i = np.arange(N)
    old = n[i,a]
    mask = np.arange(4)[None,:]!=a[:,None]
    fail = old==0
    good = old>=3
    repair = fail[:,None]&(n>=3)
    damage = good[:,None]&(n==0)
    return dict(failure_auc=auc(p['prior'][:,0],fail),
                conditional_rescue_auc=auc(p['conditional'][:,:,0,2][mask&fail[:,None]],repair[mask&fail[:,None]]),
                conditional_harm_auc=auc(p['conditional'][:,:,2,0][mask&good[:,None]],damage[mask&good[:,None]]),
                rescue_auc=auc(p['rescue'][mask],repair[mask]),harm_auc=auc(p['harm'][mask],damage[mask]),
                pred_rescue=p['rescue'][mask].mean(),true_rescue=repair[mask].mean(),
                pred_harm=p['harm'][mask].mean(),true_harm=damage[mask].mean())


def run(s,cuts):
    ds = [load(s,r) for r in range(R)]
    d = ds[0]
    for v in ds[1:]:
        for k in ('prefix','ctx','y','twins'):
            torch.testing.assert_close(v[k],d[k])
        torch.testing.assert_close(v['pre'][:,0],d['pre'][:,0])
    release = json.loads((ROOT.parent/'b25/anchors.json').read_text())
    y = d['y'].numpy()
    out = np.stack([v['out'][:,0].numpy() for v in ds])
    n = (out.argmax(-1)==y[None,:,None]).sum(0)
    blocks,diag = {},[]
    i = np.arange(N)
    with (ROOT/f'{s}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('scene seed method source chosen truth twin n0 n1 n2 n3 g0 g1 g2 g3 release0 release1 release2 release3'.split())
        for seed in SEEDS:
            actions,p = plans(d,seed,cuts)
            np.savez_compressed(ROOT/f'prediction{s}_{seed}.npz',**p)
            diag.append(diagnostics(p,n))
            a = actions['base']
            old = n[i,a]
            opp = (old==0)&(n.max(1)>=3)
            for k,b in actions.items():
                changed = a!=b
                z = out[:,i,b]
                g = z.argmax(-1)
                bad = g!=y
                accept,forced = quota(z.max(-1),release[f'mean{seed}'],15)
                accept = accept.reshape(R,N)
                m = n[i,b]
                rescue = (old==0)&(m>=3)
                harm = (old>=3)&(m==0)
                features = np.column_stack([changed,opp,rescue,harm,rescue.astype(int)-harm,bad.mean(0),
                                            m==0,2*(bad&accept).mean(0),m*(4-m)/6,(m==0)&(np.ptp(g,axis=0)==0),
                                            (old==0)&(m>0),(old>0)&(m==0),changed*p['rescue'][i,b],
                                            changed*p['harm'][i,b],changed*p['gain'][i,b],
                                            forced.reshape(R,N).mean(0),opp&changed])
                blocks.setdefault(k,[]).append(features.reshape(-1,B,len(FIELDS)).sum(1))
                w.writerows(zip(range(s,s+N),[seed]*N,[k]*N,a,b,y,d['twins'].int().tolist(),
                                *n.T,*g,*accept.astype(int)))
    result = {k:np.mean(v,0) for k,v in blocks.items()}
    np.savez(ROOT/f'blocks{s}.npz',**result)
    report = dict(prediction={k:float(np.mean([v[k] for v in diag])) for k in diag[0]},
                  metrics={k:metrics(v.sum(0),N) for k,v in result.items()})
    (ROOT/f'{s}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(s,report['metrics']['auto']['net'],flush=True)
    return result


def metrics(v,size):
    nums = v.copy()
    nums[5:10] /= size
    return dict(zip(FIELDS,nums.tolist()),utilization=v[2]/v[1])


def summarize(results):
    ix = np.random.default_rng(28).integers(N//B,size=(len(TEST),10000,N//B))
    scores,draws = {},{}
    for k in results[0]:
        blocks = np.stack([r[k] for r in results])
        scores[k] = metrics(blocks.sum((0,1)),len(TEST)*N)
        draws[k] = sum(v[j].sum(1) for v,j in zip(blocks,ix))
    intervals = {}
    for a,b in [('auto','base'),('net','b27'),('net','rescue'),('auto','net'),('auto','same_slots'),('net','base')]:
        t = draws[a]-draws[b]
        t[:,5:10] /= len(TEST)*N
        intervals[a+'-minus-'+b] = {k:[scores[a][k]-scores[b][k],*np.percentile(t[:,j],[1.25,98.75]).tolist()]
                                    for j,k in enumerate(FIELDS)}
    ok = intervals['auto-minus-base']['net'][1]>0 and all(scores['auto'][k]<=scores['base'][k] for k in FIELDS[5:8])
    report = dict(metrics=scores,intervals=intervals,passed=bool(ok))
    (ROOT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(ok,intervals['auto-minus-base']['net'])


if __name__=='__main__':
    cuts = calibrate()
    summarize([run(s,cuts) for s in TEST])
