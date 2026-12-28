"""Evaluate frozen B40.2, its geometric controls and source-only feature gate."""
import csv
import json
from b41_bank import DOMAINS, RUNS, ROOT, np, release
from b41_dp import two
from b402 import schedule
from b40 import data, TRAIN, CAL, features, interval, torch


def distances(x,mu,scale,precision):
    z = (x[:,37:]-mu)/scale
    return ((z@precision)*z).sum(1)


def reference():
    x = data(TRAIN)[0][:,37:]
    mu,scale = x.mean(0),x.std(0).clip(min=.001)
    precision = np.linalg.inv(np.cov(((x-mu)/scale).T)+.05*np.eye(len(mu)))
    ref = mu,scale,precision
    distance = distances(data(CAL)[0],*ref)
    cutoff = np.quantile(distance,.95)
    np.savez_compressed(ROOT/'reference.npz',mu=mu,scale=scale,precision=precision,
                        calibration=distance,cutoff=cutoff)
    return ref,cutoff


def decide(entry,pilot,ref,cutoff):
    # No exit, second shot, domain identity, release list or truth available here.
    ok = np.isfinite(entry).all((1,2,3))&np.isfinite(pilot).all((1,2))
    m = len(ok)
    distance = np.full(m,np.nan)
    forecast = np.full(m,np.nan)
    actions = dict(fixed=np.zeros(m,int),late=np.ones(m,int))
    if pilot.shape[1]==3:
        x = features(entry[ok],pilot[ok],3)[1]
        values,_,q,_,_ = schedule(x)
        distance[ok] = distances(x,*ref)
        forecast[ok] = q[:,0]-q[:,1]
        for key in ('geometry','tree','raw','b402'):
            actions[key] = np.zeros(m,int)
            actions[key][ok] = values[key]
        actions['gate'] = actions['b402']*(distance<=cutoff)
    else:
        actions['structural'] = actions['fixed'].copy()
    return actions,ok,distance,forecast


def outcomes(c):
    # Unobservable tuples are assigned -1, which can never match a label.
    batch,frames,n,_ = c.shape
    reps = (frames-11)//2
    z = np.repeat(c[:,:10],reps,axis=0)
    a = np.repeat(c[:,10],reps,axis=0)
    pred = np.full((batch*reps,2),-1,int)
    for act in (0,1):
        b = c[:,11+act::2].reshape(-1,n,2)
        valid = (np.isfinite(z[:,:7]).all((1,2,3)) & np.isfinite(a).all((1,2))
                 & np.isfinite(b).all((1,2)))
        pred[valid,act] = two(z[valid],a[valid],b[valid],3,5+act).argmin(1)
    return pred.reshape(batch,reps,2)


def load(domain):
    parts = []
    for j in range(RUNS):
        with np.load(ROOT/f'{domain}_{j:02d}.npz') as f:
            assert np.array_equal(f['common'],release(DOMAINS[domain][0],j))
            parts.append(tuple(f[k] for k in ['seed','truth','common','centers','valid']))
    return tuple(map(np.concatenate,zip(*parts)))


def evaluate(domain,ref,cutoff,out):
    seed,truth,keep,c,views = load(domain)
    acts,ok,distance,forecast = decide(c[:,:5],c[:,10],ref,cutoff)
    pred = outcomes(c)
    m,r,_ = pred.shape
    idx = np.arange(m)
    runs = np.repeat(np.arange(RUNS),m//RUNS)
    np.savez_compressed(ROOT/f'{domain}_policy.npz',seed=seed,truth=truth,common=keep,pred=pred,
                        eligible=ok,distance=distance,forecast=forecast,**acts)
    errors = {}
    results = {}
    for name,act in acts.items():
        y = pred[idx,:,act]
        err = y!=truth[:,None]
        errors[name] = err
        gain = errors['fixed'].astype(int)-err
        results[name] = dict(errors=int(err[keep].sum()),all_errors=int(err.sum()),
                             failed=int((y[keep]<0).sum()),first=int(err[keep,0].sum()),
                             switches=int(act[keep].sum()),rescued=int((gain[keep]>0).sum()),
                             harmed=int((gain[keep]<0).sum()))
        out.writerows(zip([domain]*m,runs,seed,keep.astype(int),[name]*m,5+act,err.sum(1),
                          (y<0).sum(1),(gain>0).sum(1),(gain<0).sum(1)))
    stats = dict(released=int(keep.sum()),trials=int(keep.sum()*r),repeats=r,
                 missing_input=int((keep&~ok).sum()),results=results)
    if 'gate' not in acts:
        return stats
    def totals(a):
        return (a*keep[:,None]).reshape(RUNS,-1).sum(1)
    for target in ('gate','b402'):
        diff = {k:interval(totals(e.astype(int)-errors[target])) for k,e in errors.items() if k!=target}
        stats[target+'_saved'] = diff
        stats[target+'_passes'] = all(diff[k][1]>0 for k in ('fixed','geometry','tree'))
    stats['fallback_passes'] = stats['gate_saved']['b402'][1]>0
    # Diagnostic random veto of the same number of proposed changes within each batch.
    flagged = distance>cutoff
    changed = acts['b402']!=acts['gate']
    delta = errors['b402'].astype(int)-errors['gate']
    rng = np.random.default_rng(4100)
    random_gain = np.zeros(10000,int)
    for j in range(RUNS):
        select = (runs==j)&keep&(acts['b402']==1)
        k = int(changed[select].sum())
        if k:
            gain = (errors['b402'][select].astype(int)-errors['fixed'][select]).sum(1)
            random_gain += gain[rng.random((10000,len(gain))).argsort(1)[:,:k]].sum(1)
    stats['diagnostics'] = dict(
        flagged=int((keep&flagged).sum()),changed=int((keep&changed).sum()),
        rescued=int((delta[keep]>0).sum()),harmed=int((delta[keep]<0).sum()),
        random_veto_mean=float(random_gain.mean()),random_veto_range=np.percentile(random_gain,[2.5,97.5]).tolist())
    for name,mask in [('in_range',~flagged),('outside',flagged)]:
        sel = keep&ok&mask&(acts['b402']==1)
        gain = errors['fixed'].astype(int)-errors['b402']
        stats[name] = dict(switched=int(sel.sum()),net=int(gain[sel].sum()),
                           forecast=float(r*forecast[sel].sum()),
                           saved_first=int(gain[sel,0].sum()))
    return stats


if __name__=='__main__':
    torch.set_num_threads(2)
    ref,cut = reference()
    report = dict(cutoff=float(cut))
    with (ROOT/'jobs.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('domain run seed common method second errors failed rescued harmed'.split())
        for domain in DOMAINS:
            row = evaluate(domain,ref,cut,out)
            report[domain] = row
            print(domain,row.get('diagnostics'),[(k,s['errors'],s['failed']) for k,s in row['results'].items()],flush=True)
    (ROOT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
