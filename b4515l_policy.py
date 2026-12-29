"""B45.15l. Fit and apply simple rules on the same measurement channels."""
import numpy as np
from b4515i_policy import cutoff,newton

INPUTS={'level','precision','raw','raw_precision','between','b'}
FIXED=['mean','median','plane13','weighted']
LINEAR=['fisher16','fisher48','logit48','unprojected','view0','view1','between16']
NAMES=FIXED+LINEAR
MAIN='logit48'


def expand(t,p):
    z=np.log1p(p)
    return np.column_stack([t,z,(t-.5)*z])


def matrices(obs):
    if set(obs)!=INPUTS:
        raise ValueError('Unrecognized channels')
    t,p=obs['level'],obs['precision']
    if any(obs[k].shape!=(len(t),16) for k in INPUTS-{'b'}) or obs['b'].shape!=(len(t),):
        raise ValueError('Bad dimensions')
    if not all(np.isfinite(x).all() for x in obs.values()) or (p<0).any() or (obs['raw_precision']<0).any():
        raise ValueError('Invalid measurements')
    weighted=(t*p).sum(1)/p.sum(1).clip(min=1.e-12)
    fixed=np.column_stack([t.mean(1),np.median(t,axis=1),t[:,10:12].mean(1),weighted])
    y=expand(t,p)
    return fixed,[t,y,y,expand(obs['raw'],obs['raw_precision']),y[:,::2],y[:,1::2],obs['between']]


def fit(obs):
    """Equal early and late blocks in the training split. Single prefixes suffice at inference."""
    _,data=matrices(obs)
    count=len(data[0])//2
    if len(data[0])!=2*count or count<2:
        raise ValueError('Need two complete class blocks')
    rows={}
    for name,x in zip(LINEAR,data,strict=True):
        mu=x.mean(0)
        std=x.std(0).clip(min=1.e-8)
        e,d=np.split((x-mu)/std,2)
        if name.startswith(('fisher','between')):
            a=np.vstack([e-e.mean(0),d-d.mean(0)])
            w=np.linalg.solve(a.T@a/(2*count)+.1*np.eye(x.shape[1]),(d-e).mean(0))
            log={}
        else:
            signed=np.column_stack([np.vstack([-e,d]),np.repeat([-1.,1.],count)])
            v,log=newton(signed,True)
            w=v[:-1]
            log.update(intercept=float(v[-1]))
        # Standardization and any intercept are absorbed into the fitted cutoff.
        weights=w/std
        pred=np.einsum('ni,i->n',x,weights)
        rule=cutoff(*np.split(pred,2))
        rows[name]=dict(weights=weights.tolist(),**rule,mean=mu.tolist(),scale=std.tolist(),diagnostic=log)
    return rows


def apply(obs,model):
    fixed,data=matrices(obs)
    if set(model)!=set(LINEAR):
        raise ValueError('Missing fitted rule')
    values=[np.einsum('ni,i->n',x,model[k]['weights'])-model[k]['cut']
            for k,x in zip(LINEAR,data,strict=True)]
    scores=np.column_stack([fixed-.5,*values])
    if not np.isfinite(scores).all():
        raise ArithmeticError('Invalid score')
    return dict(margins=scores,choices=1+(scores>=0).astype('i1'))
