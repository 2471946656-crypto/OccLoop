"""Separate forward screen and evaluator labels. No state passed from labels into screening."""
import numpy as np
from b4512_lens import BITS
from b4513_grid import (ROOT, CASES, SELECT, ERROR, V,D,A,OMEGA,SLEW, bank, shards)
from b4513_motion import screen

PICK = np.column_stack([np.tile(np.arange(4),(len(CASES),1)),SELECT])
DELETED = np.repeat([1,2,3],8)


def labels(raw,actual,envelope):
    """Per-assignment reference paths. Neither an inferred direction nor a family is needed."""
    delta = np.stack([raw-actual,raw-actual[:,:,::-1]],axis=2)
    square = (delta**2).sum(4)
    dist = np.sqrt(square.max(3))
    cost = square[:,[4,8]].sum(3)
    first,last = cost.argmin(2).T
    ties = (cost[:,:,0]==cost[:,:,1]).any(1)
    lost = ~np.isfinite(cost).all((1,2))
    truth = (first^last).astype('i1')
    truth[ties|lost] = -1
    past_error = dist[:,:4].min(2).max(1)
    ref = []
    for omit in (1,2,3):
        idx = np.delete(np.arange(5),omit)+4
        which = first[:,None,None]^BITS[None]
        errs = dist[np.arange(len(raw))[:,None,None],idx[None,None],which]
        ref.append((errs.max(2)<=ERROR)&(past_error[:,None]<=ERROR)&
                   (truth[:,None]==BITS[:,3]))
    paths = np.concatenate(ref,1)
    case = np.arange(len(raw))%len(CASES)
    ignored = np.where(case==0,0,(case-1)%3+1)
    intended = paths & ((ignored[:,None]==0)|(ignored[:,None]==DELETED))
    genuine = dist.min(2).copy()
    row = np.flatnonzero(ignored)
    genuine[row,4+ignored[row]] = 0.
    max_error = genuine.max(1)
    speed,spacing,acceleration,rate,slew = envelope.T
    limits = np.stack([speed<=V,spacing>=D,acceleration<=A,rate<=OMEGA,slew<=SLEW],axis=1)
    return dict(truth=truth,lost=lost,tied=ties,max_error=max_error,limits=limits,
                reference=paths,intended=intended)


def block(f):
    raw = f['restored'][:,PICK].reshape(-1,9,2,2)
    measured = screen(raw)
    # Evaluator-only geometry follows the blind screening step.
    actual = np.repeat(f['actual'],len(CASES),axis=0)
    envelope = np.repeat(f['envelope'],len(CASES),axis=0)
    truth = labels(raw,actual,envelope)
    return dict(seed=np.repeat(f['seed'],len(CASES)),keep=np.repeat(f['keep'],len(CASES)),
                **measured,**truth)


def load(split,law):
    blocks = []
    for j in shards(split,law):
        with np.load(bank(split,law,j)) as f:
            blocks.append(block(f))
    return {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def available(a):
    return a['valid'] & a['prefix'] & a['unique']


def pool(split):
    if split not in ('fit','select'):
        raise ValueError('Only use development splits')
    a,b = (load(split,law) for law in ('R','B'))
    return {k:np.concatenate([a[k],b[k]]) for k in a}
