"""Stateful kinematic inference with independent lanes along the batch axis."""
import json
import numpy as np
from b444_physics import OUT as PREVIOUS, NAMES, BANK
from b444_mix import logsum, logprob

PARAMS = json.loads((PREVIOUS/'controls.json').read_text())
NG = len(BANK)
# HMM forgetting, tempered likelihood, and a bank of self-adaptive frequency estimates.
FILTERS = [(f'hmm_{i}_{j}','hmm',h,beta) for i,h in enumerate((.02,.12,.45))
           for j,beta in enumerate((.5,1.,2.))]
FILTERS += [(f'frequency_{i}','frequency',rate,1.) for i,rate in enumerate((.04,.15,.45))]
FILTERS += [(f'forget_{i}','forget',rate,1.) for i,rate in enumerate((.75,.93,.98))]


def soft(z):
    return np.exp(logprob(z,-1))


def expert(z,no_dp=False):
    """z is (stream, time, permutation, expert). Outputs contain no learned gating signal."""
    assert z.ndim==4 and z.shape[2:]==(6,len(NAMES))
    n = len(NAMES)-2 if no_dp else len(NAMES)
    raw = z[:,:,:,:n]
    temp = np.array(PARAMS['T'][:n])
    p = np.exp(logprob(raw/temp,2))
    support = logprob(logsum(raw[:,:,:,:NG],2),2)
    return p,support


def weights(log_support,n,mass=.75):
    others = np.full((*log_support.shape[:2],n-NG),np.log((1-mass)/(n-NG)))
    return np.concatenate([np.log(mass)+log_support,others],2)


def mix(p,w):
    return np.einsum('...ck,...k->...c',p,w)


def adaptive(support,valid,kind,rate,beta):
    """A posterior can be used now. Commit state only for a valid current measurement."""
    n,h,k = support.shape
    state = np.full((n,k),1/k)
    trail = np.zeros_like(state)
    output = np.empty_like(support)
    for t in range(h):
        s = support[:,t]
        ok = valid[:,t,None]
        if kind=='hmm':
            prior = (1-rate)*state+rate/k
            post = soft(np.log(prior)+beta*s)
            update = post
        elif kind=='frequency':
            post = soft(np.log(state.clip(min=1.e-30))+s)
            update = rate*post+(1-rate)*state
        elif kind=='forget':
            post = soft(s+trail)
            evidence = (s-np.max(s,axis=1,keepdims=True)).clip(-4.,0.)
            trail = np.where(ok,rate*(trail+evidence),trail)
            update = post
        else:
            raise ValueError(kind)
        state = np.where(ok,update,state)
        output[:,t] = np.log(post.clip(min=1.e-60))
    return output


def traditional(row):
    p,support = expert(row['logit'])
    predictions = {}
    for name,kind,rate,beta in FILTERS:
        logw = adaptive(support,row['valid'],kind,rate,beta)
        predictions[name] = mix(p,np.exp(weights(logw,p.shape[-1]))).argmax(2)
        predictions[name+'_pure'] = mix(p[:,:,:,:NG],np.exp(logw)).argmax(2)
    return predictions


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


def history(now,valid,reset=False):
    """Return the trace *before* incorporating each observation, at two time scales."""
    n,t,k,f = now.shape
    past = np.zeros((n,t,k,2*f+1),dtype='f')
    if reset:
        return past
    quick = np.zeros_like(now[:,0])
    slow = np.zeros_like(quick)
    warm = np.zeros((n,1,1),dtype='f')
    for i in range(t):
        past[:,i,:,:f] = quick
        past[:,i,:,f:2*f] = slow
        past[:,i,:,-1:] = warm
        ok = valid[:,i,None,None]
        quick = np.where(ok,.4*now[:,i]+.6*quick,quick)
        slow = np.where(ok,.065*now[:,i]+.935*slow,slow)
        warm = np.where(ok,.065+.935*warm,warm)
    return past


def prepare(row,variant,reset=False):
    p,support = expert(row['logit'],no_dp=variant=='no_dp')
    logw = weights(support,p.shape[-1])
    now = signals(p,logw)
    if variant!='memoryless':
        now = np.concatenate([now,history(now,row['valid'],reset)],3)
    return now,logw,p
