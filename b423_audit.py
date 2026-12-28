"""Retrospective velocity-fitted DP and error concentration audit."""
from b423 import IDS,np,ROOT,json,interval,dp


def smooth(c):
    z = c.copy()
    # Fit each exterior x-ordered track over the same five frames as the learned costs.
    t = np.arange(-2,3)*.1
    for idx in (slice(0,5),slice(5,10)):
        segment = c[:,idx]
        avg = segment.mean(1,keepdims=True)
        slope = ((segment-avg)*t[None,:,None,None]).sum(1,keepdims=True)/np.dot(t,t)
        z[:,idx] = avg+slope*t[None,:,None,None]
    return z


def audit():
    with np.load(ROOT/'transfer_policy.npz') as f:
        b = {k:f[k] for k in f.files}
    fitted = []
    for j in IDS:
        with np.load(ROOT/f'transfer{j}.npz') as f:
            fitted.append(dp(smooth(f['restored'])).reshape(-1,4))
    pred = np.stack(fitted)
    keep = b['common']
    truth = b['truth'][:,:,None]
    learned = (b['learned']!=truth)&keep[:,:,None]
    baseline = (pred!=truth)&keep[:,:,None]
    counts = learned.sum(2)
    report = dict(fitted_errors=int(baseline.sum()),saved=interval((baseline.astype(int)-learned).sum((1,2))),
                  recurrence=np.bincount(counts[keep],minlength=5).tolist())
    for k,sl in [('reliable',slice(0,40)),('misleading',slice(40,80)),('transition',slice(80,160))]:
        report[k] = dict(released=int(keep[:,sl].sum()),errors=int(learned[:,sl].sum()),
                         fitted=int(baseline[:,sl].sum()))
    np.savez_compressed(ROOT/'audit.npz',fitted=pred)
    (ROOT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    audit()
