"""Reproducible single-draw evidence. Expects only observed centers and no simulator IDs."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

from b422_fit import costs
from b43_fit import extra
from b43_fit import geometry, scores, smooth
from b432_fit import EXPERTS, M, restore, run
from b41_dp import two
from b44_bank import ROOT, HARD, CAL, TEST

RULES = [*EXPERTS,'dp','fitted']
SCALE = np.array([1.,1.,100.,100.,100.,100.,100.,100.,.1,.1])
GRID = [(a,b) for a in (0.,.25,.5,.75,.9,1.) for b in (.1,.3,1.,3.,10.)]
ANISO = (.1,.3,.5,1.,2.,3.,10.)
CACHE = Path('runs/b44')
FITTING = [('b43',j) for j in range(88,124)]+[('b44',j) for j in HARD]
TUNING = [('b44',j) for j in CAL if j<24]
CALIBRATING = [('b44',j) for j in CAL if j>=24]


def singles(c):
    """Unroll offline repeats. Shape (B, 12, 3, 2), one second snapshot per decision."""
    assert c.shape[1:] == (15,3,2)
    return np.concatenate([np.repeat(c[:,:11],4,axis=0),c[:,11:].reshape(-1,1,3,2)],1)


def choices(score,n=10):
    return score[:,:,:n].argmin(1)


def method_features(score,n=10):
    scaled = score[:,:,:n]*SCALE[:n]
    one,two_,three = np.sort(scaled,axis=1)[:,:3].transpose(1,0,2)
    gap = two_-one
    per = np.stack([np.arcsinh(one),np.log1p(gap),np.log1p(three-one),
                    gap/(abs(one)+gap+1e-5*SCALE[:n])],-1)
    sel = choices(score,n)
    i,j = np.triu_indices(n,1)
    return np.column_stack([per.reshape(len(score),-1),sel[:,i]==sel[:,j]])


@lru_cache(maxsize=1)
def anchor():
    return restore()


def incumbent(score):
    # Match exactly B43.2's pre-scaling convention, including float32 arithmetic.
    net,meta = anchor()
    labels = choices(score,8)
    cols = []
    for k in range(8):
        val = score[:,:,k].astype('f')
        l,r,t = np.sort(val,1)[:,:3].T
        scale = 1 if k<2 else 100
        cols.extend([np.arcsinh(l*scale),np.log1p((r-l)*scale),np.log1p((t-l)*scale),
                     (r-l)/(abs(l)+r-l+1e-5)])
    i,j = np.triu_indices(8,1)
    cols.extend((labels[:,i]==labels[:,j]).T)
    now,repeat = run(net,np.column_stack(cols),meta['mu'],meta['sd'])
    rank = now+meta['weight']*repeat
    return labels[np.arange(len(labels)),rank.argmin(1)]


def one_batch(c):
    assert c.shape[1:]==(12,3,2)
    valid = np.isfinite(c).all(axis=(1,2,3))
    c = np.nan_to_num(c)
    z,a,b = c[:,:10],c[:,10],c[:,11]
    x = np.concatenate([costs(z,a,b),extra(z,a,b)],axis=-1)
    raw = scores(x,M)
    raw['dp'] = two(z,a,b,3,5)
    fitted = smooth(z)
    raw['fitted'] = two(fitted,a,b,3,5)
    score = np.stack([raw[k] for k in RULES],axis=2)
    # Controls tuned on the fitting runs only. Weight the y acceleration by beta
    # by scaling that coordinate before applying the same DP.
    interp = np.column_stack([geometry(x,alpha,beta).argmin(1) for alpha,beta in GRID])
    accel = []
    for beta in ANISO:
        scale = np.array([1.,np.sqrt(beta)])
        accel.append(two(fitted*scale,a*scale,b*scale,3,5).argmin(1))
    return dict(valid=valid,score=score,initial=incumbent(score).astype('i1'),
                grids=interp.astype('i1'),anisotropic=np.column_stack(accel).astype('i1'))


def merge(rows):
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def evidence(c):
    return merge([one_batch(c[i:i+128]) for i in range(0,len(c),128)])


def source(name,j):
    return Path(name)/('run%02d.npz'%j if name=='b43' else 'run%03d.npz'%j)


def stream(name,j):
    with np.load(source(name,j)) as f:
        a = evidence(singles(f['restored']))
        return dict(**a,y=np.repeat(f['truth'],4),seed=np.repeat(f['seed'],4),
                    common=np.repeat(f['common'],4))


def cached(name,j):
    file = CACHE/f'{name}_{j:03d}.npz'
    with np.load(file) as f:
        return {k:f[k] for k in f.files}


def load(ids):
    return merge([cached(name,j) for name,j in ids])


def prepare():
    torch.set_num_threads(2)
    CACHE.mkdir(parents=True,exist_ok=True)
    with np.load('b43/follow_policy.npz') as f:
        old = {k:f[k] for k in ['router',*RULES,'seed','truth']}
    for i,(name,j) in enumerate(FITTING+TUNING+CALIBRATING):
        row = stream(name,j)
        if name=='b43':
            for key in ('seed','truth'):
                np.testing.assert_array_equal(row['y' if key=='truth' else key],np.repeat(old[key][j-88],4))
            np.testing.assert_array_equal(old['router'][j-88].ravel(),np.where(row['valid'],row['initial'],-1))
            for k,p in zip(RULES,choices(row['score']).T):
                np.testing.assert_array_equal(old[k][j-88].ravel(),np.where(row['valid'],p,-1))
        np.savez(CACHE/f'{name}_{j:03d}.npz',**row)
        if (i+1)%12==0:
            print(i+1,flush=True)


if __name__=='__main__':
    prepare()
