"""Controlled post-test intervention on the lateral effect of the bypass trajectory."""
import json
import numpy as np
import torch
from b44 import interval
from b44_bank import TIME,P,limits,optical
from b44_evidence import singles
from b443_bank import OUT, file, path
from b443_policy import Checker
from b443_dev import observed
from b443_physics import LABELS

ROOT = OUT/'intervention'
LEVELS = (1.,.5,0.,-1.)
METHODS = ('capped','initial','hard_template','integrated1_2','nominal','dp','fitted')
IDS = list(range(72,96))


def render(j):
    with np.load(file(j)) as f:
        seeds,truth,params,original = f['seed'],f['truth'],f['params'],f['frames']
        old = f['restored']
        valid = f['common']
    with np.load(OUT/'design.npz') as f:
        hom = f['hom']
    frames,centers,bounds,legal = [],[],[],[]
    for factor in LEVELS:
        inner,c,check,ok = [],[],[],[]
        for i,(seed,y,p0) in enumerate(zip(seeds,truth,params)):
            p = p0.copy()
            p[16:18] *= factor
            z = path(TIME,p,P[y])
            B = limits(z)
            distance,speed,acc,fwd = B
            feasible = (distance>.12 and speed<2.6 and acc<21 and fwd>0. and abs(z[...,0]).max()<=.72)
            if factor==1.:
                assert feasible
                shots,restored = original[i],old[i]
            else:
                *_,shots,restored = optical(seed,p,y,hom,path)
                np.testing.assert_array_equal(shots[:10],original[i,:10])
            inner.append(shots[10:])
            c.append(restored)
            check.append(B)
            ok.append(feasible)
        frames.append(inner)
        centers.append(c)
        bounds.append(check)
        legal.append(ok)
    np.savez_compressed(ROOT/f'run{j:03d}.npz',common=valid,truth=truth,seed=seeds,
                        levels=LEVELS,inner=np.stack(frames[1:]),restored=centers,
                        bounds=bounds,feasible=legal)


def score(j,checker):
    with np.load(ROOT/f'run{j:03d}.npz') as f:
        d = {k:f[k] for k in ['common','truth','seed','feasible']}
        data = f['restored']
    scores = []
    for c in data:
        x = singles(c)
        ok = np.isfinite(x).all((1,2,3))
        table = observed(x)
        learned,_ = checker.solve(table)
        votes = dict(zip(LABELS,table.argmin(1).T))
        votes.update(learned)
        scores.append({k:np.where(ok,votes[k],-1).reshape(80,4).astype('i1') for k in METHODS})
    for k in METHODS:
        d[k] = np.stack([s[k] for s in scores])
    return d


def report(data,keep):
    res = dict(scenes=int(keep.sum()),decisions=int(keep.sum()*4))
    for k in METHODS:
        item = {}
        wrong = (data[k]!=data['truth'][:,None,:,None])&keep[:,None,:,None]
        # For each alternative, positive means removing/changing the influence reduces errors.
        for i,gamma in enumerate(LEVELS):
            diff = wrong[:,0].astype(int)-wrong[:,i]
            item[str(gamma)] = dict(errors=int(wrong[:,i].sum()),persistent=int(wrong[:,i].all(2).sum()),
                                    corrected=int((diff>0).sum()),new_errors=int((diff<0).sum()),
                                    saved=interval(diff.sum((1,2)),1))
        res[k] = item
    return res


def main():
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True)
    checker = Checker()
    parts = []
    for j in IDS:
        if not (ROOT/f'run{j:03d}.npz').exists():
            render(j)
        parts.append(score(j,checker))
        if j%4==3:
            print('processed',j,flush=True)
    data = {k:np.stack([a[k] for a in parts]) for k in parts[0]}
    with np.load(OUT/'policy.npz') as original:
        for k in METHODS:
            np.testing.assert_array_equal(data[k][:,0],original[k][IDS],err_msg=k)
        for k in ('seed','truth','common'):
            np.testing.assert_array_equal(data[k],original[k][IDS])
    mask = data['common']
    all_feasible = data['feasible'].all(1)
    feasible = data['feasible']
    summary = dict(levels=LEVELS,full=report(data,mask),feasible=report(data,mask&all_feasible),
                   paired_zero=report(data,mask&feasible[:,2]),
                   invalid_by_condition=(mask[:,None]&~feasible).sum((0,2)).tolist())
    np.savez_compressed(ROOT/'policy.npz',**data)
    (ROOT/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary['invalid_by_condition'],summary['feasible']['capped'])


if __name__=='__main__':
    main()
