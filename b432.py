"""Independent evaluation of a conditional selector. Diagnostics are not additional trials."""
from b432_fit import ROOT,torch,json,np,EXPERTS,restore,infer
from b43 import interval,auc

IDS = range(88,124)
AUX = ('pick','now','future','disagree')
COMPARE = ('dp','fitted','phase','linear','smooth','cubic','bounded','tuned','refit','votes','b42','b43')


def report(b,prior):
    keep = b['common']
    pred = {k:a for k,a in b.items() if k not in ('truth','seed','common',*AUX)}
    e = {k:a!=b['truth'][:,:,None] for k,a in pred.items()}
    z = e['router']
    details = {}
    for k,a in e.items():
        delta = (a.astype(int)-z)*keep[:,:,None]
        diff = (a.all(2).astype(int)-z.all(2))*keep
        same = np.all(pred[k]==pred[k][:,:,:1],axis=2)
        details[k] = dict(errors=int(a[keep].sum()),first=int(a[keep,0].sum()),all_errors=int(a.sum()),
                          missing=int((pred[k][keep]<0).sum()),persistent=int(a[keep].all(1).sum()),
                          same_wrong=int((keep&same&a.all(2)&(pred[k][:,:,0]>=0)).sum()),
                          saved=interval(delta.sum((1,2))),saved_first=interval(delta[:,:,0].sum(1)),
                          saved_persistent=interval(diff.sum(1)),
                          rescued=int((delta>0).sum()),harmed=int((delta<0).sum()))
    # Freeze first-draw selected expert for the secondary risk target.
    choice = b['pick'][keep,0]
    chosen = np.stack([e[k][keep] for k in EXPERTS],1)[np.arange(len(choice)),choice]
    actual = z[keep][:,1:].all(1)
    fixed = chosen[:,1:].all(1)
    p = b['future'][keep,0]
    q = b['disagree'][keep,0]
    diagnostics = {}
    for name,y in [('selected_candidate',fixed),('reselected',actual)]:
        diagnostics[name] = dict(events=int(y.sum()),predicted=float(p.sum()),auc=auc(y,p),
            brier=float(((p-y)**2).mean()),prior_brier=float(((prior-y)**2).mean()),
            disagreement_auc=auc(y,q),disagreement_brier=float(((q-y)**2).mean()),
            flagged=int((p>=.5).sum()),hits=int(((p>=.5)&y).sum()),
            bins=[[lo,int(mask.sum()),float(p[mask].sum()),int(y[mask].sum())]
                  for lo,hi in [(0,.1),(.1,.25),(.25,.5),(.5,.75),(.75,1.01)]
                  for mask in [(p>=lo)&(p<hi)]])
    return dict(released=int(keep.sum()),trials=int(keep.sum()*4),results=details,
                passed=all(details[k]['saved'][1]>0 and details[k]['saved_persistent'][0]>=0 for k in COMPARE),
                picks={k:int((b['pick'][keep]==i).sum()) for i,k in enumerate(EXPERTS)},
                risk=diagnostics,oracle_errors=int(np.stack([e[k][keep] for k in EXPERTS]).all(0).sum()))


def main():
    torch.set_num_threads(2)
    net,m = restore()
    rows = []
    for j in IDS:
        with np.load(ROOT/f'run{j:02d}.npz') as f:
            pred,aux = infer(f['restored'],net,m)
            rows.append(dict(seed=f['seed'],common=f['common'],truth=f['truth'],**pred,**aux))
    bank = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(ROOT/'follow_policy.npz',**bank)
    result = {}
    for key,part in [('all',slice(None)),('cycloid',slice(12)),('slow',slice(12,24)),('mix',slice(24,None))]:
        r = report({k:v[part] for k,v in bank.items()},m['prior'])
        result[key] = r
        print(key,r['passed'],[(k,v['errors'],v['persistent']) for k,v in r['results'].items()],
              r['risk']['reselected'],flush=True)
    (ROOT/'follow.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
