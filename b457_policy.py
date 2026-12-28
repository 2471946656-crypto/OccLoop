"""Only the selected dual-camera centers and their timestamps enter inference."""
import numpy as np
from b457_grid import V,D,EPS,P,METHODS
from b456_clearance import decode

INVERSE = np.array([np.flatnonzero((P==a.argsort()).all(1))[0] for a in P])
SMOOTH = .04


def dp(x,t,penalty=SMOOTH):
    """DP on the last two absolute slot mappings, with the entrance order fixed."""
    y = np.where(np.isfinite(x),x,0.)
    valid = np.isfinite(x).all((1,2,3))
    height = y[:,0,None]
    last = None
    for k,dt in enumerate(np.diff(t)):
        target = y[:,k+1,P]
        v = (target[:,None]-height[:,:,None])/dt
        energy = np.square(v).sum((3,4))*dt
        if last is not None:
            if penalty:
                change = np.square(v[:,None]-last[:,:,:,None]).sum((4,5))
                cost = energy+(cost[:,:,:,None]+penalty*2*change/(dt+prev)).min(1)
            else:
                cost = energy+cost.min(1)[:,:,None]
        else:
            cost = energy
        height,last,prev = target,v,dt
    by_exit = cost.min(1)[:,INVERSE]
    by_exit[~valid] = np.inf
    return by_exit


def best(cost):
    ok = np.isfinite(cost).any(1)
    return np.where(ok,cost.argmin(1),-1)


def predict(x,t):
    if len(t) not in (4,5) or x.shape[1:]!=(len(t),3,2):
        raise ValueError('need two boundaries and two or three interior sets')
    drop = [np.delete(np.arange(len(t)),i) for i in range(1,len(t)-1)]
    result = dict(squared=best(dp(x,t,0.)),dp=best(dp(x,t)))
    for name,weight in [('trim_speed',0.),('trim_dp',SMOOTH)]:
        choices = np.stack([dp(x[:,indices],t[indices],weight) for indices in drop])
        result[name] = best(choices.min(0))
    chains = []
    for i in range(1,len(t)-1):
        ids = [0,i,len(t)-1]
        chains.append(best(dp(x[:,ids],t[ids],0.)))
    hist = (np.stack(chains)[:,:,None]==np.arange(6)).sum(0)
    majority = hist.max(1)*2>len(chains)
    result['vote'] = np.where(majority,hist.argmax(1),result['trim_dp'])
    conditional = np.full(len(x),-1)
    inconsistent = np.zeros(len(x),bool)
    for i,sets in enumerate(x):
        answer = decode(sets,t,V,D,EPS,bad=1)
        if answer['status']=='conditional':
            conditional[i] = np.flatnonzero((P==answer['exit_to_entry']).all(1))[0]
        inconsistent[i] = answer['status']=='premises_inconsistent'
    result['conditional'] = conditional
    return np.stack([result[m] for m in METHODS],axis=1).astype('i1'),majority,inconsistent
