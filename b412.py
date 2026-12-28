"""Prospective replay with a causal, label-free rolling typicality monitor."""
from collections import deque
from numpy.lib.stride_tricks import sliding_window_view
from b41 import np, ROOT, RUNS, json, torch, decide, outcomes, interval
from b40_noise import draws
from b412_bank import lists

WINDOW = 24


def thresholds(calibration):
    # Separate history for each run and pilot replicate.
    x = calibration.reshape(12,160,4)
    return np.quantile(np.median(sliding_window_view(x,WINDOW,axis=1),axis=-1),[.025,.975])


def monitor(dist,lo,hi):
    recent = deque(maxlen=WINDOW)
    med = np.full(len(dist),np.nan)
    for i,v in enumerate(dist):
        if np.isfinite(v):
            recent.append(v)
        if len(recent)==WINDOW:
            med[i] = np.median(recent)
    return med,(med<lo)|(med>hi)


def stream(j):
    with np.load(ROOT/f'run{j+152}.npz') as s,np.load(ROOT/f'combined_{j+16:02d}.npz') as t:
        assert np.array_equal(t['common'],lists(j)[80:160])
        grid,future,_,_ = draws(j+152,s['centers'])
        z = s['observed'][...,:2].mean(2).astype(float)
        coords = np.concatenate([z,grid[:,0,3:4],future[:,0,:4].reshape(160,8,3,2)],axis=1)
        def splice(a,b):
            return np.concatenate([a[:80],b,a[80:]])
        return splice(s['seed'],t['seed']),splice(s['label'],t['truth']),splice(coords,t['centers'])


def run(j,ref,cut,bounds,source=stream):
    seed,truth,c = source(j)
    actions,valid,d,forecast = decide(c[:,:5],c[:,10],ref,cut)
    med,veto = monitor(d,*bounds)
    shuffle = np.random.default_rng(412000+j).permutation(len(d))
    _,random_order = monitor(d[shuffle],*bounds)
    actions['rolling'] = actions['b402']*(~veto)
    actions['shuffled'] = actions['b402']*(~random_order[shuffle.argsort()])
    pred = outcomes(c)
    return dict(seed=seed,truth=truth,centers=c,common=lists(j),eligible=valid,distance=d,
                median=med,veto=veto,forecast=forecast,shuffle=shuffle,pred=pred,**actions)


def summary(bank,mask):
    keep = bank['common']&mask
    proposal = bank['b402'].astype(bool)
    changed = bank['veto']&proposal
    pairs = bank['pred']!=bank['truth'][:,:,None,None]
    losses = {}
    details = {}
    for name in ('fixed','late','geometry','tree','raw','b402','gate','rolling','shuffled'):
        act = bank[name]
        err = np.where(act[:,:,None]==1,pairs[:,:,:,1],pairs[:,:,:,0])
        losses[name] = err
        gain = losses['fixed'].astype(int)-err
        details[name] = dict(errors=int(err[keep].sum()),switches=int(act[keep].sum()),
                             first=int(err[keep,0].sum()),rescued=int((gain[keep]>0).sum()),
                             harmed=int((gain[keep]<0).sum()))
    saved = {name:interval(((e.astype(int)-losses['rolling'])*keep[:,:,None]).sum((1,2)))
             for name,e in losses.items() if name!='rolling'}
    delta = losses['b402'].astype(int)-losses['rolling']
    # Offline random veto with matched counts in each run of the reported slice.
    k = (changed&keep).sum(1)
    m = (proposal&keep).sum(1)
    budget = ((losses['b402'].astype(int)-losses['fixed'])*keep[:,:,None]).sum((1,2))
    return dict(released=int(keep.sum()),flagged=int((keep&bank['veto']).sum()),changed=int(k.sum()),
                rescued=int((delta[keep]>0).sum()),harmed=int((delta[keep]<0).sum()),
                random_veto_net=float((budget*k/m.clip(min=1)).sum()),
                passed=all(saved[k][1]>0 for k in ('fixed','geometry','tree','b402')),
                results=details,saved=saved)


if __name__=='__main__':
    torch.set_num_threads(2)
    with np.load(ROOT/'reference.npz') as f:
        ref = f['mu'],f['scale'],f['precision']
        cut = f['cutoff']
        bounds = thresholds(f['calibration'])
    rows = [run(j,ref,cut,bounds) for j in range(RUNS)]
    bank = {k:np.stack([row[k] for row in rows]) for k in rows[0]}
    assert np.array_equal(bank['common'],np.load(ROOT/'follow_release.npz')['common'])
    np.savez_compressed(ROOT/'follow_policy.npz',**bank)
    report = dict(bounds=bounds.tolist())
    for key,start,stop in [('all',0,240),('before',0,80),('novel',80,160),('after',160,240),
                           ('arrival',80,104),('settled',104,160),('return',160,184),('restored',184,240)]:
        mask = (np.arange(240)>=start)&(np.arange(240)<stop)
        row = summary(bank,mask)
        report[key] = row
        print(key,row['changed'],[v['errors'] for v in row['results'].values()],row['saved']['b402'])
    (ROOT/'follow.json').write_text(json.dumps(report,indent=2)+'\n')
