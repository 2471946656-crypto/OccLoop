"""Post hoc feasible witnesses, visibility, localization, and release checks."""
import json
import numpy as np
from b31_scene import ROOT,T,PERM,motion,bounds
from b31_observe import VISIBLE


def audit(s):
    with np.load(ROOT/f'tracks{s}.npz') as f:
        seed,params,label,kind,twin,lim = [f[k] for k in ('seed','params','label','kind','twin','bounds')]
    x = np.load(ROOT/f'observed{s}.npz')['measure']
    gt = np.stack([motion(T,p,PERM[l]) for p,l in zip(params,label)])
    truth = np.sort(gt[...,0][:,VISIBLE],axis=2)
    error = abs(x[...,0]-truth[:,:,None])
    assert np.all(np.diff(truth,axis=2)>0)
    n = len(x)
    cross = (PERM[label]!=np.arange(3)).any(1)
    assert (lim[:,0]>.12).all() and (lim[:,1]<1.65).all() and (lim[:,2]<8).all() and (lim[:,3]>.015).all()
    report = dict(n=n,crossings=int(cross.sum()),min_distance=lim[:,0].min(),max_speed=lim[:,1].max(),
                  max_accel=lim[:,2].max(),x_error_median=np.median(error),x_error_max=error.max())
    if s<350000:
        return report
    mask = (kind==0)&twin
    # Only an offline lower bound: hold other latent parameters fixed.
    feasible = np.array([[bounds(p,a)[0] for a in PERM] for p in params[mask]])
    assert feasible[np.arange(mask.sum()),label[mask]].all()
    np.savez_compressed(ROOT/f'witness{s}.npz',seed=seed[mask],feasible=feasible)
    probs = np.load(ROOT/f'posterior{s}.npz')['joint'][:,mask]
    ambiguous = feasible.sum(1)>1
    accepted = probs.max(-1)>=.9
    hit = probs.argmax(-1)==label[mask][None,:,None]
    locked = accepted.any(2)
    first = accepted.argmax(2)
    correct = np.take_along_axis(hit,first[:,:,None],axis=2)[:,:,0]
    report['regular_twin'] = dict(feasible_histogram=np.bincount(feasible.sum(1),minlength=7).tolist(),
        ambiguous=int(ambiguous.sum()),high_with_witness=(locked&ambiguous).sum(1).mean(),
        high_wrong_with_witness=(locked&ambiguous&~correct).sum(1).mean(),
        committed_first_wrong=(locked&~correct).sum(1).mean(),
        later_repaired=(locked&~correct&hit[:,:,-1]).sum(1).mean())
    return report


if __name__=='__main__':
    d = {s:audit(s) for s in (330000,340000,350000,360000)}
    (ROOT/'audit.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d)
