"""Observability control. The specialized decoder knows the class of adjacent swap motions."""
import json
from itertools import combinations
import numpy as np
import torch

from b443_twins import TWIN,N,MASK,SEEDS,P,name,envelope,STANDARD,SHIFT
from b443_dev import observed
from b443_policy import Checker
from b44_evidence import two, smooth, singles


def contract(c):
    # Separate pair detectors. No latent order, timing labels or other histories as input.
    x = c[:,:,:,0]
    start = np.diff(x[:,:5].mean(1),axis=1)
    end = np.diff(x[:,5:10].mean(1),axis=1)
    order = np.tile(np.arange(3),(len(c),1))
    for frame,baseline in zip([10,11],[start,end]):
        separation = np.diff(x[:,frame],axis=1)/baseline.clip(min=1e-6)
        pair = separation.argmin(1)
        for i in [0,1]:
            which = (pair==i)&(separation[:,i]<.74)
            order[which,i:i+2] = order[which,i:i+2][:,::-1]
    return (order[:,None]==P).all(2).argmax(1)


def decode(c,schedule):
    valid = np.isfinite(c).all((1,2,3))
    data = np.nan_to_num(c)
    i,j = (int(x*8) for x in schedule)
    z,a,b = data[:,:10],data[:,10],data[:,11]
    scores = dict(dp=two(z,a,b,i,j,).argmin(1),
                  fitted=two(smooth(z),a,b,i,j).argmin(1),specialized=contract(data))
    if schedule==STANDARD:
        pred,_ = Checker().solve(observed(c))
        scores['capped'] = pred['capped']
    return {k:np.where(valid,v,-1) for k,v in scores.items()}


def check():
    torch.set_num_threads(2)
    outputs = []
    for start in range(0,N,10):
        with np.load(name(start)) as f:
            a = f['restored']
            b = f['moved']
            # All four baseline histories have identical pixels. Compute once, repeat predictions.
            old = decode(singles(a),STANDARD)
            new = decode(singles(b.reshape(-1,15,3,2)),SHIFT)
            cmp = []
            images = f['shifted']
            for i,j in combinations(range(4),2):
                match = (images[:,i]==images[:,j]).all((2,3,4))
                cmp.append(match[:,0:1]&match[:,1:])
            entries = dict(seed=f['seed'],truth=f['truth'],common=f['common'],bounds=f['bounds'],
                           aliased_shifted=np.stack(cmp,1))
            entries.update({'standard_'+k:np.repeat(v.reshape(-1,1,4),4,axis=1) for k,v in old.items()})
            entries.update({'shifted_'+k:v.reshape(-1,4,4) for k,v in new.items()})
            outputs.append(entries)
    rows = {k:np.concatenate([a[k] for a in outputs]) for k in outputs[0]}
    np.testing.assert_array_equal(rows['common'],MASK)
    np.testing.assert_array_equal(rows['seed'],SEEDS)
    assert np.all(np.diff(np.sort(rows['truth'],1),axis=1)>0)
    d,v,a,y = np.moveaxis(rows['bounds'],-1,0)
    assert d.min()>.12 and v.max()<2.6 and a.max()<21 and y.min()>0
    labels = rows['truth'][MASK,:,None]
    n = 16*int(MASK.sum())
    stats = dict(quartets=N,released=int(MASK.sum()),decisions=n,minimum_errors=3*n//4,
                 continuous_bounds=envelope(),sampled_bounds=[d.min(),v.max(),a.max(),y.min()],
                 shifted_duplicated_quartet_draws=int(rows['aliased_shifted'][MASK].any(1).sum()))
    for k,z in rows.items():
        if k.startswith(('standard_','shifted_')):
            wrong = z[MASK]!=labels
            if k.startswith('standard_'):
                assert (wrong.sum(1)>=3).all()
            stats[k] = dict(errors=int(wrong.sum()),persistent=int(wrong.all(2).sum()),
                            first=int(wrong[:,:,0].sum()),missing=int((z[MASK]<0).sum()))
    return stats,rows


if __name__=='__main__':
    summary,pred = check()
    np.savez_compressed(TWIN/'policy.npz',**pred)
    (TWIN/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
