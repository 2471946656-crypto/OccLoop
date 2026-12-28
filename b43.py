"""Held-out evaluation. Repeats are nested inside the same scene, never votes."""
from b43_fit import ROOT,np,json,torch,infer
from b43_bank import TEST
from b39 import interval

STRESS = range(76,88)
CONTROLS = ('dp','phase','cubic','smooth','tuned','b42')


def auc(y,p):
    if not y.any() or y.all():
        return None
    neg = np.sort(p[~y])
    pos = p[y]
    ranks = (neg.searchsorted(pos)+neg.searchsorted(pos,side='right'))/2
    return float(ranks.mean()/len(neg))


def risk_stats(e,prob,keep,prior):
    y = e[keep][:,1:].all(1)
    p = prob[keep][:,0,2]
    flag = p>=.5
    bins = []
    for a,b in zip([0,.1,.25,.5,.75],[.1,.25,.5,.75,1.01]):
        sel = (p>=a)&(p<b)
        bins.append([a,int(sel.sum()),float(p[sel].mean()) if sel.any() else None,int(y[sel].sum())])
    return dict(events=int(y.sum()),predicted=float(p.sum()),auc=auc(y,p),
                brier=float(((p-y)**2).mean()),constant_brier=float(((prior-y)**2).mean()),
                flagged=int(flag.sum()),hits=int((flag&y).sum()),bins=bins)


def report(b,prior):
    keep = b['common']
    pred = {k:a for k,a in b.items() if k not in ('truth','seed','common','prob')}
    errors = {k:a!=b['truth'][:,:,None] for k,a in pred.items()}
    base = errors['base']
    new = errors['b43']
    details = {}
    for k,e in errors.items():
        diff = (e.astype(int)-new)*keep[:,:,None]
        recur = (e.all(2).astype(int)-new.all(2))*keep
        same = np.all(pred[k]==pred[k][:,:,:1],axis=2)
        details[k] = dict(errors=int(e[keep].sum()),all_errors=int(e.sum()),first=int(e[keep,0].sum()),
                          missing=int((pred[k][keep]<0).sum()),persistent=int(e[keep].all(1).sum()),
                          same_wrong=int((keep&same&e.all(2)&(pred[k][:,:,0]>=0)).sum()),
                          saved=interval(diff.sum((1,2))),saved_first=interval(diff[:,:,0].sum(1)),
                          saved_persistent=interval(recur.sum(1)),
                          better=int((diff.sum(2)>0).sum()),worse=int((diff.sum(2)<0).sum()))
    veto = (pred['base']!=pred['b43'])&keep[:,:,None]
    avail = (pred['base']!=pred['tuned'])&keep[:,:,None]
    benefit = base.astype(int)-new
    possible = (base.astype(int)-errors['tuned'])*avail
    expected = (possible.sum((1,2))*veto.sum((1,2))/avail.sum((1,2)).clip(min=1)).sum()
    route = dict(disagree=int(avail.sum()),changed=int(veto.sum()),rescued=int((benefit[keep]>0).sum()),
                 harmed=int((benefit[keep]<0).sum()),oracle=int((possible>0).sum()),random_net=float(expected),
                 cleared=int((keep&base.all(2)&~new.all(2)).sum()),created=int((keep&~base.all(2)&new.all(2)).sum()))
    return dict(released=int(keep.sum()),trials=int(4*keep.sum()),results=details,
                passed=all(details[k]['saved'][1]>0 and details[k]['saved_persistent'][0]>=0 for k in CONTROLS),
                routing_passed=details['base']['saved'][1]>0,routing=route,
                risk=risk_stats(base,b['prob'],keep,prior))


def evaluate():
    torch.set_num_threads(2)
    m = json.loads((ROOT/'model.json').read_text())
    rows = []
    for j in (*TEST,*STRESS):
        with np.load(ROOT/f'run{j:02d}.npz') as f:
            predictions,prob = infer(f['restored'],m)
            rows.append(dict(seed=f['seed'],common=f['common'],truth=f['truth'],prob=prob,**predictions))
    bank = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(ROOT/'policy.npz',**bank)
    output = {}
    for key,part in [('main',slice(32)),('cycloid',slice(16)),('slow',slice(16,32)),('stress',slice(32,None))]:
        r = report({k:a[part] for k,a in bank.items()},m['rate'])
        output[key] = r
        print(key,r['passed'],r['routing_passed'],[(k,v['errors'],v['persistent']) for k,v in r['results'].items()],
              r['routing'],r['risk'],flush=True)
    (ROOT/'results.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    evaluate()
