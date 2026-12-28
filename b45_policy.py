"""Blind policy API. Input consists solely of anonymous observed centers and known times."""
import numpy as np
from b45_grid import THRESH, P, T, PAIRS, GRID, OUT, choice
from b45_dp import velocity,solve

RATIOS = (.1,.3,.5,1.,2.,3.,10.)
NETWORKS = ('net','net2','net3')
DYNAMIC = ('nominal','fitted','linear',*NETWORKS)
BASELINE = int(np.flatnonzero((PAIRS==[4,8]).all(1))[0])


def features(pre):
    """Five inlet centroids along the conveyor. No access to the later observations."""
    assert pre.shape[1:]==(5,3,2)
    y = pre[:,:,:,1].mean(2)
    return np.where(np.isfinite(y),y,(OUT[:5]-.7)*.62)


def estimators(pre,cfg):
    y = features(pre)
    out = {}
    slope = ((y-y.mean(1,keepdims=True))@np.arange(-2,3)/.4).clip(.6,.64)
    for name,speed in [('nominal',.62),('fitted',slope[:,None])]:
        out[name] = OUT[:5].mean()+(np.array([-.14,.14])-y.mean(1,keepdims=True))/speed
    x = (y-cfg['mu'])/cfg['std']
    out['linear'] = np.column_stack([x,np.ones(len(x))])@cfg['linear']
    for name in NETWORKS:
        a,b,w,v = (cfg[name+'_'+str(k)] for k in range(4))
        out[name] = (np.tanh(x@a+b)@w+v)*cfg['ys']+cfg['ym']
    return out


def timing(pre,cfg):
    times = estimators(pre,cfg)
    schedules = {k:choice(v) for k,v in times.items()}
    schedules.update({k:np.full(len(pre),int(cfg[k])) for k in ('fixed_spread','fixed_dp')})
    schedules['middle'] = np.full(len(pre),BASELINE)
    return schedules


def encode(order):
    return (order[:,None]==P).all(2).argmax(1)


def trades(edge,active,once):
    order = np.tile(np.arange(3),(len(edge),1))
    for k in range(2):
        use = active[:,k].copy()
        if k and once:
            use &= ~(active[:,0]&(edge[:,0]==edge[:,1]))
        for i in range(2):
            mask = use&(edge[:,k]==i)
            order[mask,i:i+2] = order[mask,i:i+2][:,::-1]
    return encode(order)


def rules(x):
    """Order by lateral coordinate. Longitudinal extrema identify the displaced pair."""
    z = x[:,10:]
    y = z[...,1]
    pair = np.sort(np.stack([y.argmin(2),y.argmax(2)],-1),axis=2)
    dx = np.diff(z[...,0],axis=2)
    edge = np.where(pair[...,1]-pair[...,0]==1,pair[...,0],dx.argmin(2))
    spread = trades(edge,np.ptp(y,2)>THRESH,True)
    gaps = np.diff(x[:,:10,:,0].reshape(-1,2,5,3).mean(2),axis=2)
    ratios = dx/gaps.clip(1.e-6)
    contraction = trades(ratios.argmin(2),ratios.min(2)<.74,False)
    return dict(spread=spread,contract=contraction)


def predict(x,pairs,ratios):
    """Batch vectorization only. Each row sees ten exterior and two chosen interior frames."""
    assert x.shape[1:]==(12,3,2)
    ok = np.isfinite(x).all((1,2,3))
    x = np.nan_to_num(x)
    res = rules(x)
    v0 = velocity(x[:,4::-1],-.04)
    v1 = velocity(x[:,5:10],.04)
    i,j = GRID[PAIRS[pairs]].T
    dt = np.column_stack([i+.04,j-i,T+.04-j])
    for ratio in ratios:
        scale = np.array([1.,np.sqrt(ratio)])
        z = solve(*(x[:,k]*scale for k in [4,10,11,5]),v0*scale,v1*scale,dt,.04)
        res[f'dp_{ratio:g}'] = encode(z['dp'])
    return {k:np.where(ok,v,-1).astype('i1') for k,v in res.items()}


def all_pairs(obs,ratios):
    """Run isolated policies over offline alternatives. obs shape (B, 36, 3, 2)."""
    assert obs.shape[1:]==(36,3,2)
    names = ['spread','contract']+[f'dp_{ratio:g}' for ratio in ratios]
    idx = np.arange(len(obs)*2*len(PAIRS))
    out = {k:np.empty(len(idx),dtype='i1') for k in names}
    for start in range(0,len(idx),1024):
        r = idx[start:start+1024]
        sample,ix = np.divmod(r,len(PAIRS))
        seed,draw = np.divmod(sample,2)
        selected = 10+13*draw[:,None]+PAIRS[ix]
        observed = np.concatenate([obs[seed,:10],obs[seed[:,None],selected]],1)
        for k,v in predict(observed,ix,ratios).items():
            out[k][r] = v
    return {k:v.reshape(len(obs),2,len(PAIRS)) for k,v in out.items()}
