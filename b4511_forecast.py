"""B45.11. Prefix-only features and a locked three-to-two target transfer.

Only an unlabeled five-frame prefix enters the score functions. Physical
qualification on the reference path is a separate target for the evaluator.
No images, individual trajectories or reference identities are exported.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import permutations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from b456_clearance import coefficient, GUARD
from b456_geometry import linear_limits
from b45_external import anonymize
from b453_trios import PATH, SHA, URL

ROOT = Path('b45/forecast')
SLOTS = np.array([0, 3, 4, 5, 8])
SPANS = [(i,j) for m in (3,4,5) for i,j in [(0,m),(m,8)]]
BASES = ['past_peak','entry_last','project_peak','entry_mean']
INPUTS = BASES + ['change_spacing','peak_speed','entry_spacing','peak_accel','past_entry']
FLOOR = .0001
RIDGE = .001
N = 3600
INCLUDED = 3240
COUNTS = {2:10,3:12}


def digest(path):
    with open(path, 'rb') as f:
        return sha256_stream(f)


def sha256_stream(f):
    h = sha256()
    for chunk in iter(lambda:f.read(1 << 20), b''):
        h.update(chunk)
    return h.hexdigest()


def masks(n):
    return np.stack([np.random.default_rng([451101,n,j]).permutation(N)<INCLUDED
                     for j in range(COUNTS[n])])


def blocks(archive,n):
    """Yield one complete recording at a time without crossing block boundaries."""
    if digest(archive)!=SHA:
        raise ValueError('Expected the original Zenodo 1470446 archive')
    with ZipFile(archive) as z:
        names = sorted(k for k in z.namelist() if k.startswith(f'data/{n}AB/') and k.endswith('.txt'))
        assert len(names)==COUNTS[n]
        for j,name in enumerate(names):
            data = np.loadtxt(BytesIO(z.read(name)))
            assert data.shape==(54001,3*n+1)
            np.testing.assert_allclose(data[:,0],np.arange(54001)/15,atol=.00051,rtol=0)
            paths = data[:-1,1:].reshape(N,15,n,3)[...,:2].copy()
            assert np.isfinite(paths).all() and paths.min()>=0 and paths.max()<=1
            yield j,paths


def prefix_tracks(prefix):
    """Assign neighboring unlabeled prefix sets and propagate entrance order."""
    if prefix.ndim!=4 or prefix.shape[1]!=5 or prefix.shape[2] not in COUNTS or prefix.shape[3]!=2:
        raise ValueError('Need five 2D observations of two or three points')
    if not np.isfinite(prefix).all():
        raise ValueError('Invalid prefix')
    perms = np.array(list(permutations(range(prefix.shape[2]))))
    idx = np.arange(len(prefix))[:,None]
    order = np.broadcast_to(perms[0],(len(prefix),len(perms[0])))
    out = [prefix[:,0]]
    for a,b in zip(prefix[:,:-1].swapaxes(0,1),prefix[:,1:].swapaxes(0,1)):
        cost = np.square(b[:,perms]-a[:,None]).sum((2,3))
        hop = perms[cost.argmin(1)]
        order = hop[idx,order]
        out.append(b[idx,order])
    return np.stack(out,axis=1)


def spacing(frame):
    i,j = np.triu_indices(frame.shape[1],1)
    return np.linalg.norm(frame[:,i]-frame[:,j],axis=-1).min(1)


def features(prefix):
    """Geometry and nine scalar features. Distances use archive units, time uses frames."""
    track = prefix_tracks(prefix)
    c = coefficient(track.shape[2])
    v,d = linear_limits(track,np.arange(5))
    end = track[:,-1]
    ent,first = spacing(end),spacing(track[:,0])
    mean = (end-track[:,0])/4
    last = np.linalg.norm(end-track[:,-2],axis=2).max(1)
    rate = np.linalg.norm(mean,axis=2).max(1)
    accel = np.linalg.norm(np.diff(track,n=2,axis=1),axis=3).max((1,2))
    _,proj = linear_limits(np.stack([end,end+8*mean],axis=1),np.array([0,8]))
    def safe(x):
        return np.maximum(x,FLOOR)
    ratios = np.stack([c*safe(space)/(5*safe(speed))
                      for space,speed in [(d,v),(ent,last),(proj,v),(ent,rate)]],axis=1)
    x = np.column_stack([ratios,safe(ent)/safe(first),safe(v),safe(ent),safe(accel),safe(d)/safe(ent)])
    raw = 5*v < c*d*(1-GUARD)
    return np.log(x),raw


def event(dense):
    """Scoring only. Dense paths are never passed to either forecast."""
    assert dense.shape[1]==9
    c = coefficient(dense.shape[2])*(1-GUARD)
    v,d = linear_limits(dense,np.arange(9))
    whole = 5*v<c*d
    hops = []
    for start,end in SPANS:
        v,d = linear_limits(dense[:,start:end+1],np.arange(start,end+1))
        hops.append((end-start)*v<c*d)
    qualified = np.logical_and.reduce(hops)
    assert not (whole&~qualified).any()
    return qualified,whole


def prefix_and_reference(x,j):
    n = x.shape[2]
    prefix,_ = anonymize(x[:,:5].copy(),np.random.default_rng([451102,n,j]))
    a,raw = features(prefix)
    good,whole = event(x[:,4:13])
    return dict(x=a,past=raw,qualified=good,whole=whole)


def auc(y,score):
    """P(score-positive > score-negative) with half weight for tied pairs."""
    if not (np.any(y) and np.any(~y)):
        return None
    pos = score[y]
    neg = np.sort(score[~y])
    u = np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right')
    return float(u.sum())/(2*len(neg)*len(pos))


def scale(x,model):
    return np.column_stack([np.ones(len(x)),(x-model['mean'])/model['std']])


def probability(x,model):
    return 1/(1+np.exp(-np.clip(scale(x,model)@model['beta'],-45,45)))


def fit(x,labels):
    model = dict(mean=x.mean(0).tolist(),std=np.maximum(x.std(0),1.e-8).tolist())
    X = scale(x,model)
    beta = np.zeros(X.shape[1])
    penalty = np.eye(len(beta))*RIDGE
    penalty[0,0] = 0
    for iteration in range(60):
        y = 1/(1+np.exp(-np.clip(X@beta,-45,45)))
        grad = X.T@(y-labels)/len(y)+penalty@beta
        if abs(grad).max()<1.e-11:
            break
        hessian = X.T@((y*(1-y))[:,None]*X)/len(y)+penalty
        beta -= np.linalg.solve(hessian,grad)
    if abs(grad).max()>=1.e-9:
        raise RuntimeError('fit did not converge')
    return dict(model,beta=beta.tolist(),gradient=float(abs(grad).max()),steps=iteration)


def calibrate(y,score):
    order = np.argsort(-score,kind='stable')
    value = score[order]
    end = np.r_[value[1:]!=value[:-1],True]
    k = np.arange(1,len(y)+1)
    ok = end & (k>=100) & (20*np.cumsum(~y[order])<=k)
    if not ok.any():
        return None
    return float(value[np.flatnonzero(ok)[-1]])


def plans(x,raw,model):
    scores = dict(geometry=x[:,model['selected']],logistic=probability(x,model))
    flags = dict(past=raw)
    for tag,score in scores.items():
        cut = model['thresholds'][tag]
        flags[tag] = np.zeros(len(x),bool) if cut is None else score>=cut
    return scores,flags


def flag_stats(y,flag):
    n = int(flag.sum())
    misses = int((flag&~y).sum())
    return dict(flagged=n,false_flags=misses,coverage=n/len(y),
                violation=misses/n if n else None,
                recall=(n-misses)/int(y.sum()) if y.any() else None,
                meets_target=bool(n*20>=len(y) and misses*20<=n))


def develop(archive):
    observed = []
    files = {f'n{n}':masks(n) for n in COUNTS}
    for j,x in blocks(archive,3):
        table = prefix_and_reference(x,j)
        keep = files['n3'][j]
        observed.append((table['x'][keep],table['qualified'][keep]))
    mat = np.concatenate([z[0] for z in observed[:8]])
    y = np.concatenate([z[1] for z in observed[:8]])
    model = fit(mat,y)
    model.update(names=INPUTS,ridge=RIDGE,floor=FLOOR,
                 train_windows=len(y),train_qualified=int(y.sum()),archive_hash=SHA)
    cal = observed[8:]
    geo_auc = [[auc(target,a[:,k]) for a,target in cal] for k in range(4)]
    selected = int(np.mean(geo_auc,axis=1).argmax())
    model.update(geometry_aucs=geo_auc,selected=selected,rule=BASES[selected],
                 logistic_aucs=[auc(target,probability(a,model)) for a,target in cal])
    v,y = [np.concatenate(q) for q in zip(*cal)]
    scores = dict(geometry=v[:,selected],logistic=probability(v,model))
    model['thresholds'] = {tag:calibrate(y,p) for tag,p in scores.items()}
    model.update(calibration_windows=len(y),calibration_qualified=int(y.sum()),
                 calibration_flags={tag:flag_stats(y,p) for tag,p in plans(v,np.zeros(len(v),bool),model)[1].items() if tag!='past'})
    return model,files


def save(obj,path):
    path.write_bytes((json.dumps(obj,indent=1,allow_nan=False)+'\n').encode())


def lock(archive):
    model,files = develop(archive)
    save(model,ROOT/'model.json')
    np.savez_compressed(ROOT/'masks.npz',**files)
    print('Training and calibration',model['train_qualified'],model['calibration_qualified'],
          model['rule'],model['thresholds'],model['calibration_flags'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['develop'])
    p.add_argument('--archive',type=Path,default=PATH)
    args = p.parse_args()
    lock(args.archive)
