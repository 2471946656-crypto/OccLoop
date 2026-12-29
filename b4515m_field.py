"""Matched spatial chromatic misregistration. Camera-side nuisance, never an input."""
import numpy as np
from b4515m_camera import X,Y

TYPES=['G','R','T']
XY=np.stack([X-79.5,Y-59.5])
ACROSS=np.stack([-XY[1],XY[0]])


def strengths(seed):
    rng=np.random.default_rng([451633,int(seed)])
    return rng.choice([-1.,1.],2)*rng.uniform(.0015,.0035,2)


def field(kind,magnitude):
    v=np.asarray(magnitude)
    if v.shape!=(2,) or not np.isfinite(v).all() or max(abs(v))>.004:
        raise ValueError('Expected two bounded slopes')
    if kind=='G':
        return None
    if kind not in ('R','T'):
        raise ValueError('Unknown dispersion')
    return v[:,None,None,None]*(XY if kind=='R' else ACROSS)
