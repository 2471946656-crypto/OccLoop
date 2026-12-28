"""Real-trajectory controls. Only aggregate results leave the local data loader."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from b45_dp import solve,velocity
from b45_grid import ROOT, PAIRS, TICKS

SOURCE = 'https://motchallenge.net/data/3DZeF20Lables.zip'
ARCHIVE = Path('runs/b45/3DZeF20Lables.zip')
SHA = '63c8de6423862297069c2daa9f1629f07cd89ec0c0384b57c97dadf2f63bf6f3'
VIEWS = {'xyz':[2,3,4],'top':[5,6],'front':[12,13]}
LENGTHS = (7188,900,1800,910)
SIZES = (2,5,2,5)
EVEN,MIDDLE = [int(np.flatnonzero((TICKS[PAIRS]==p).all(1))[0]) for p in [(5,11),(6,10)]]


def source(path,download=False):
    if download and not path.exists():
        from urllib.request import urlopen
        with urlopen(SOURCE,timeout=45) as f:
            content = f.read(2000000)
        if hashlib.sha256(content).hexdigest()!=SHA:
            raise ValueError('Check source revision before proceeding')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(content)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest()!=SHA:
        raise ValueError('Wrong 3D-ZeF archive')
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        for k,(length,n) in enumerate(zip(LENGTHS,SIZES),1):
            raw = z.read(f'3DZeF20Lables/train/ZebraFish-{k:02}/gt/gt.txt')
            a = np.loadtxt(io.BytesIO(raw),delimiter=',')
            assert a.shape==(length*n,19) and np.isfinite(a).all()
            a = a[np.lexsort((a[:,1],a[:,0]))].reshape(length,n,19)
            np.testing.assert_array_equal(a[:,:,0],np.tile(np.arange(1,length+1)[:,None],(1,n)))
            np.testing.assert_array_equal(a[:,:,1],np.tile(np.arange(1,n+1),(length,1)))
            yield a


def anonymize(x,rng):
    """Return the coordinate sets and a separate map retained only by the evaluator."""
    p = np.argsort(rng.random(x.shape[:-1]),axis=-1)
    tmp = np.take_along_axis(x,p[...,None],axis=-2)
    rank = np.lexsort(tuple(np.moveaxis(tmp,-1,0)[::-1]),axis=-1)
    ids = np.take_along_axis(p,rank,axis=-1)
    return np.take_along_axis(x,ids[...,None],axis=-2),ids


def approach(pre,gap):
    """Closest predicted interaction. Uses five pre frames only."""
    speed = velocity(pre[:,::-1],-1.)
    i,j = np.triu_indices(pre.shape[2],1)
    x = pre[:,-1,i]-pre[:,-1,j]
    v = (speed[:,i]-speed[:,j])*(gap/16)
    denom = (v*v).sum(2)
    t = np.divide(-(x*v).sum(2),denom,out=np.full_like(denom,8.),where=denom>1e-14).clip(2,14)
    closest = np.square(x+t[...,None]*v).sum(2).argmin(1)
    point = t[np.arange(len(t)),closest]
    preferred = (point[:,None]+np.array([-3,3])).clip(2,14)
    return np.square(preferred[:,None]-TICKS[PAIRS]).sum(2).argmin(1)


def timing(gap):
    return (gap*TICKS+8)//16


def infer(anon,gap):
    """Execute all isolated choices offline. The scheduler cannot see the gap or exit."""
    n = len(anon)
    stops = timing(gap)
    assert len(np.unique(stops))==len(stops) and stops[0]>0 and stops[-1]<gap
    pre,post = anon[:,:5],anon[:,4+gap:9+gap]
    picks = approach(pre,gap)
    v0,v1 = velocity(pre[:,::-1],-1.),velocity(post,1.)
    ids = np.arange(n*len(PAIRS))
    bank = {}
    batch = 32 if anon.shape[2]==5 else 512
    for start in range(0,len(ids),batch):
        row,index = np.divmod(ids[start:start+batch],len(PAIRS))
        i,j = stops[PAIRS[index]].T
        z = solve(pre[row,-1],anon[row,4+i],anon[row,4+j],post[row,0],v0[row],v1[row],
                  np.column_stack([i,j-i,gap-j]).astype(float),1.,True)
        for k,result in z.items():
            bank.setdefault(k,[]).append(result)
    return {k:np.concatenate(a).reshape(n,len(PAIRS),*a[0].shape[1:]) for k,a in bank.items()},picks


def evaluate(raw,view,stride,k,other_cap):
    gap = stride-12
    n = len(raw)//stride
    a = raw[:n*stride].reshape(n,stride,*raw.shape[1:])
    x = a[:,:,:,VIEWS[view]]
    anon,idx = anonymize(x,np.random.default_rng([4550,k,stride]))
    z,picks = infer(anon,gap)
    # The evaluator alone retains IDs and between-observation annotations.
    true = np.take_along_axis(idx[:,4].argsort(1),idx[:,4+gap],axis=1)
    cap = np.linalg.norm(np.diff(x[:,4:5+gap],axis=1),axis=-1).max((1,2))
    lo,hi = z['lower'],z['upper']
    assert np.all(lo<=cap[:,None]+1e-9)
    unique = cap[:,None]+1.e-9<hi
    valid = (lo<=other_cap+1.e-9)&(other_cap+1.e-9<hi)
    fields = {m:np.any(z[m]!=true[:,None],axis=2) for m in ('dp','speed','bottle')}
    breach = (cap>other_cap+1.e-9)[:,None]
    assert not np.any(unique&fields['bottle'])
    assert not np.any(valid&~breach&fields['bottle'])
    occ = a[:,4:gap+5,:][:,:,:,[11,18]].any((1,2,3))
    fields.update(unique=unique,available=lo+1.e-9<hi,other_cert=valid,
                  other_error=valid&fields['bottle'],breach=breach[:,0],
                  occlusion=occ,approach=picks,sequence=np.full(n,k))
    return fields


def summary(z,mask,detail=False):
    active = np.flatnonzero(mask)
    out = dict(windows=len(active),occluded=int(z['occlusion'][active].sum()),
               breached=int(z['breach'][active].sum()))
    if not len(active):
        return out
    selectors = dict(even=EVEN,middle=MIDDLE,approach=z['approach'][active])
    for m in ('dp','speed','bottle'):
        w = z[m][active]
        counts = w.sum(0)
        row = {name:int(z[m][active,index].sum()) for name,index in selectors.items()}
        row.update(random_expected=float(counts.mean()),best_fixed=int(counts.min()),
                   best_ticks=TICKS[PAIRS[counts.argmin()]].tolist(),oracle=int(w.all(1).sum()),
                   mixed=int((w.any(1)&~w.all(1)).sum()),always_correct=int((~w.any(1)).sum()))
        if detail:
            row['error_counts'] = counts.tolist()
        a,b = (z[m][active,selectors[x]] for x in ('approach','even'))
        row.update(rescues=int((b&~a).sum()),harms=int((a&~b).sum()))
        out[m] = row
    out['diagnostic'] = {key:{name:int(z[key][active,index].sum()) for name,index in selectors.items()}
                       for key in ('unique','available','other_cert','other_error')}
    out['diagnostic'].update(audited_pairs=len(active)*len(PAIRS),
                  ceiling_certified=int(z['unique'][active].sum()),
                  ceiling_wrong=int((z['unique'][active]&z['bottle'][active]).sum()),
                  any_ceiling=int(z['unique'][active].any(1).sum()),
                  mixed_ceiling=int((z['unique'][active].any(1)&~z['unique'][active].all(1)).sum()))
    return out


def experiment(archive):
    raw = list(source(archive))
    audit = dict(source=SOURCE,sha256=SHA)
    with np.load(ROOT/'design.npz') as design:
        for stride in (60,36,108):
            keep = design[f'release_{stride}']
            for view,keys in VIEWS.items():
                caps = np.array([np.linalg.norm(np.diff(a[:,:,keys],axis=0),axis=2).max() for a in raw])
                parts = [evaluate(a,view,stride,k+1,np.delete(caps,k).max()) for k,a in enumerate(raw)]
                z = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
                assert len(keep)==len(z['sequence'])
                result = dict(released=summary(z,keep,True),all=summary(z,np.ones_like(keep)),
                          with_flags=summary(z,keep&z['occlusion']),
                          without_flags=summary(z,keep&~z['occlusion']),
                          sequences=[summary(z,keep&(z['sequence']==k)) for k in range(1,5)])
                audit[f'{stride}_{view}'] = result
                row = result['released']
                print(stride,view,row['windows'],row['dp']['even'],row['dp']['approach'],flush=True)
    (ROOT/'external.json').write_text(json.dumps(audit,indent=1)+'\n',encoding='utf8')
    return audit


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,default=ARCHIVE)
    p.add_argument('--download',action='store_true',help='Download the official labeled training zip')
    args = p.parse_args()
    if args.download:
        list(source(args.archive,True))
    experiment(args.archive)
