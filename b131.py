"""A posterior over possible history lengths instead of a hard reset."""
import numpy as np
from b13 import soft, memory, METHODS, run

ALL = METHODS+['length','gated']


def history(z,method):
    if method in METHODS:
        return memory(z,method)
    n,T,_ = z.shape
    prob = np.ones((n,1))
    counts = np.zeros((n,1,6))
    output = []
    for v in z.swapaxes(0,1):
        experts = (counts+1)/(counts.sum(2,keepdims=True)+6)
        prior = (prob[:,:,None]*experts).sum(1)
        # Mass on histories at least three samples long.
        trust = prob[:,3:].sum(1)
        w = trust if method=='gated' else np.ones(n)
        used = prior*w[:,None]+(1-w[:,None])/6
        pred = (v+np.log(used)).argmax(1)
        ev = soft(v)
        likelihood = (experts*ev[:,None]).sum(2)
        gain = np.log(6*(prior*ev).sum(1))
        posterior = prob*likelihood
        posterior /= posterior.sum(1,keepdims=True)
        prob = np.column_stack([np.full(n,.05),.95*posterior])
        counts = np.concatenate([np.zeros((n,1,6)),counts+ev[:,None]],1)
        output.append((pred,w,np.zeros(n,bool),prior.max(1),gain))
    return tuple(np.stack(a,1) for a in zip(*output))


if __name__=='__main__':
    run(126000,ALL,history,'rnn_gated')
