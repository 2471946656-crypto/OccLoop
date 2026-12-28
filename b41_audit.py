"""Post hoc shared-monitor comparisons and short alternating blocks."""
from b412 import np, json, ROOT, interval, monitor


def audit(bank,bounds):
    keep = bank['common']
    pairs = bank['pred']!=bank['truth'][:,:,None,None]
    def loss(a):
        return np.where(a[:,:,None],pairs[:,:,:,1],pairs[:,:,:,0]).astype(int)*keep[:,:,None]
    fixed = loss(bank['fixed'])
    model = loss(bank['rolling'])
    results = {}
    for k in ('geometry','tree','raw','b402'):
        act = bank[k]*(~bank['veto'])
        err = loss(act)
        results[k] = dict(errors=int(err.sum()),saved_by_model=interval((err-model).sum((1,2))))
    results['first_only'] = interval((fixed-model)[:,:,0].sum(1))
    results['shuffled_vs_fixed'] = interval((fixed-loss(bank['shuffled'])).sum((1,2)))
    # Same measurements and keep masks, alternating 2L source, L novel.
    # Also match the original order at L=80 by splitting source blocks around novel.
    for length in (1,2,4,8,16,20,40,80):
        order = np.arange(240).reshape(3,-1,length).transpose(1,0,2).ravel()
        veto = np.stack([monitor(d[order],*bounds)[1][order.argsort()] for d in bank['distance']])
        err = loss(bank['b402']*(~veto))
        results[str(length)] = dict(errors=int(err.sum()),saved=interval((fixed-err).sum((1,2))))
        if length==80:
            assert np.array_equal(err,model)
    return results


if __name__=='__main__':
    bounds = json.loads((ROOT/'follow.json').read_text())['bounds']
    with np.load(ROOT/'follow_policy.npz') as f:
        result = audit(f,bounds)
    print(result)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
