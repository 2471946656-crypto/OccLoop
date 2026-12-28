"""Numerical features shared with b445_filter.py."""
import numpy as np
from kernels import BANK
NG = len(BANK)

def mix(p,w):
    return np.einsum('...ck,...k->...c',p,w)

def signals(p,logw):
    """Symmetric features. No expert index or motion label is exposed to the network."""
    ranking = np.sort(p,2)
    best,second = ranking[:,:,-1],ranking[:,:,-2]
    entropy = -(p*np.log(p.clip(min=1.e-50))).sum(2)/np.log(6.)
    winner = p.argmax(2)
    avg = mix(p,np.exp(logw))
    peers = p.mean(3)
    against_pool = np.einsum('...ck,...c->...k',p,avg)
    against_peers = np.einsum('...ck,...c->...k',p,peers)
    same_as_pool = winner==avg.argmax(2)[:,:,None]
    fraction = (winner[:,:,:,None]==winner[:,:,None,:]).mean(3)
    rel = (logw-logw.max(2,keepdims=True)).clip(-8.,0.)/4.
    has_density = np.broadcast_to(np.arange(p.shape[-1])<NG,best.shape)
    f = [rel,4*np.exp(logw),entropy,best,best-second,against_pool,against_peers,
         same_as_pool,fraction,has_density]
    return np.stack(f,3).astype('f')
