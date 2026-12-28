"""B45.1 inference boundary. Only the selected anonymous centers and physical times."""
from itertools import combinations,product
from functools import lru_cache
import numpy as np

from b45_dp import velocity
from b451_grid import A,V,EPS,TICKS,STEP,P,PAIRS

RATIOS = (.1,.3,.5,1.,2.,3.,10.)
METHODS = ('dp','physical','learned')
SCHEDULES = [()]+[(j,) for j in range(6)]+list(map(tuple,PAIRS))


@lru_cache(maxsize=3)
def paths(n):
    # A block of all interior assignments for each complete exit hypothesis.
    table = np.array(list(product(range(6),repeat=n+1)))
    return [P[t] for t in table[:,1:].T]+[P[table[:,0]].argsort(-1)]


def cost(z,ticks):
    """All marginal endpoint costs for one or more rows at the same time stamps.

    z consists of the exterior frames and the selected 0, 1 or 2 interior samples.
    No lookups of other frames, carrier metadata, truth or environment.
    """
    n = len(ticks)
    assert z.shape[1:]==(10+n,3,2)
    valid = np.isfinite(z).all((1,2,3))
    z = np.nan_to_num(z)
    t = np.r_[-.04,np.array(ticks)*STEP,1.44]
    perms = paths(n)
    a = np.broadcast_to(z[:,4,None],(len(z),len(perms[0]),3,2))
    pos = [a]+[z[:,10+j,p] for j,p in enumerate(perms[:-1])]+[z[:,5,perms[-1]]]
    delta = np.diff(t)
    speeds = [(y-x)/dt for x,y,dt in zip(pos,pos[1:],delta)]
    start = velocity(z[:,4::-1],-.04)[:,None]
    end = velocity(z[:,5:10],.04)[:,perms[-1]]
    times = np.r_[.04,delta,.04]
    accel = sum(np.square(v-w).sum(2)*2/(times[k]+times[k+1])
                for k,(v,w) in enumerate(zip([start]+speeds,speeds+[end])))
    def best(x):
        return x.reshape(len(z),6,-1).min(2)
    dp = np.stack([best(accel[:,:,0]+ratio*accel[:,:,1]) for ratio in RATIOS],2)
    # Common translations cancel in centered sets. Three points imply a 4/3
    # bound on each residual after subtracting the mean. All gaps and triples.
    y = [x-x.mean(2,keepdims=True) for x in pos]
    def largest(x):
        return np.sqrt(np.square(x).sum(-1).max(-1))
    speed = np.maximum.reduce([largest(y[j]-y[i])/((4/3)*(V*(t[j]-t[i])+2*EPS))
                               for i,j in combinations(range(n+2),2)])
    curv = np.zeros_like(speed)
    for i,j,k in combinations(range(n+2),3):
        l,r = t[j]-t[i],t[k]-t[j]
        middle = (r*y[i]+l*y[k])/(l+r)
        curv = np.maximum(curv,largest(y[j]-middle)/((4/3)*(.5*A*l*r+2*EPS)))
    ratio = best(np.maximum(speed,curv))
    # Auxiliary features for one shared predictor across all complete permutations.
    l2 = best(sum(np.square(v).sum((2,3)) for v in speeds))
    raw = np.stack([np.log(dp[:,:,3]+1e-5),np.log(l2+1e-5),
                    ratio,best(speed),best(curv),np.log(dp[:,:,1]+1e-5),np.log(dp[:,:,5]+1e-5)],2)
    info = np.concatenate([raw,raw-raw.min(1,keepdims=True),
                           np.broadcast_to(np.array([n,delta.min(),delta.max()]),(*raw.shape[:2],3))],2)
    return dp,ratio,info,valid


def collect(obs):
    """Offline action sweep. Each cost call uses only its subset, including one-shutter calls."""
    n = len(obs)
    inside = obs[:,10:].reshape(n,2,6,3,2)
    outer = np.broadcast_to(obs[:,None,:10],(n,2,10,3,2))
    rows = []
    for idx in SCHEDULES:
        x = np.concatenate([outer,inside[:,:,list(idx)]],axis=2).reshape(n*2,10+len(idx),3,2)
        rows.append(cost(x,TICKS[list(idx)]))
    return tuple(np.stack([a.reshape(n,2,*a.shape[1:]) for a in vals],axis=2)
                 for vals in zip(*rows))


def infer(cache,cfg):
    dp,physical,x,valid = cache
    dx = (x-cfg['mu'])/cfg['sd']
    hidden = np.tanh(dx@cfg['w']+cfg['b'])
    learned = -(hidden@cfg['h'])[...,0]
    vals = dict(dp=np.log(dp[...,int(cfg['index'])]+1e-5),physical=physical,learned=learned)
    # Cost gaps (whole output permutation). Ties are kept in the sets.
    res = {k:np.where(valid[...,None],a-a.min(-1,keepdims=True),0.) for k,a in vals.items()}
    res.update(valid=valid,radius=physical)
    return res


def calibrate(scores,truth):
    """One score per carrier. Max over all ticks or allowed pairs and both repetitions."""
    index = truth[:,None,None,None]
    names = dict(outer=slice(0,1),single=slice(1,7),joint=slice(7,12))
    raw = {}
    for method in METHODS:
        true_gap = np.take_along_axis(scores[method],index,-1)[...,0]
        for k,s in names.items():
            raw[method+'_'+k] = true_gap[:,:,s].max((1,2))
    return raw


def decisions(scores,method,cfg):
    gap = scores[method]
    q = lambda name: float(cfg[method+'_'+name])
    single = gap[:,:,1:7]<=q('single')
    first,second = (single[:,:,indices] for indices in PAIRS.T)
    out = dict(union=first|second,intersect=first&second,
               joint=gap[:,:,7:]<=q('joint'),
               outer=np.repeat(gap[:,:,:1]<=q('outer'),len(PAIRS),axis=2))
    return out
