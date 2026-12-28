"""Two exposures at ticks 5 and 11. No access to labels, variants or repeated trials."""
import itertools
import numpy as np
from b451_policy import cost,infer,RATIOS

BRANCHES = ('raw','centered')
GATES = [('both',0.),('low',0.),('early',0.),('late',0.)]+[
    (key,value) for key in ('joint','worst','relative') for value in (.25,.5,1.,1.5,2.,3.,5.,8.)]
GRID = list(itertools.product(BRANCHES,range(len(RATIOS)),range(len(GATES))))


def center(x):
    return x-x.mean(-2,keepdims=True)


def branch(x,cfg,centered):
    """Stack single early, single late, joint in that order."""
    assert x.shape[1:]==(12,3,2)
    obs = center(x) if centered else x
    stacks = [cost(obs[:,[*range(10),10]],[5]),cost(obs[:,[*range(10),11]],[11]),
              cost(obs,[5,11])]
    cache = [np.stack(parts,1) for parts in zip(*stacks)]
    dp,_,_,valid = cache
    s = infer(cache,cfg)
    learn = s['learned']
    pair = dp[:,:2,:,int(cfg['index'])]
    combined = np.maximum(learn[:,:2]/cfg['learn_scale'],pair/cfg['energy_scale'])
    live = (combined<=cfg['cut'])|~valid[:,:2,None]
    return dict(dp=np.where(valid[:,:,None],dp.argmin(2),-1).astype('i1'),
                net=np.where(valid,learn.argmin(2),-1).astype('i1'),
                energy=np.where(valid[:,:,None],dp.min(2),np.inf),union=live.any(1))


def bundle(x,config):
    return {k:branch(x,config[k],k=='centered') for k in BRANCHES}


def pick(energy,index):
    """A trained scale per branch and anisotropy is already divided out."""
    key,level = GATES[index]
    if key in ('early','late','both'):
        return np.full(len(energy),('early','late','both').index(key),dtype='i1')
    best = energy[:,:2].argmin(1)
    if key=='low':
        return best
    if key=='joint':
        stat = energy[:,2]
    elif key=='worst':
        stat = energy[:,:2].max(1)
    elif key=='relative':
        stat = energy[:,2]/(.1+np.minimum(energy[:,0],energy[:,1]).clip(max=1.e12))
    else:
        raise KeyError(key)
    return np.where(np.isfinite(energy[:,2])&(stat<=level),2,best)


def decode(z,scale,idx):
    branch_name,r,g = GRID[idx]
    b = z[branch_name]
    take = pick(b['energy'][:,:,r]/scale[branch_name][None,:,r],g)
    i = np.arange(len(take))
    return b['dp'][i,take,r],b['net'][i,take],take


def report_actions(z,scale,dp_index,model_index):
    p = {}
    d = z['raw']
    r = RATIOS.index(2.)
    p['dp'] = d['dp'][:,2,r]
    p['direct'] = d['net'][:,2]
    p['center_direct'] = z['centered']['net'][:,2]
    for k in BRANCHES:
        b = z[k]
        union = b['union']
        p[k+'_correction'] = np.where(union.sum(1)==1,union.argmax(1),p['dp'])
        raw_pick = b['energy'][:,:2,r].argmin(1)
        p[k+'_cheaper'] = b['dp'][np.arange(len(raw_pick)),raw_pick,r]
        for j in range(3):
            p[k+'_dp'+str(j)] = b['dp'][:,j,r]
            p[k+'_net'+str(j)] = b['net'][:,j]
    p['classical'],p['net_on_classical'],c = decode(z,scale,dp_index)
    p['matched'],p['model'],m = decode(z,scale,model_index)
    return {k:v.astype('i1') for k,v in p.items()},dict(model_choice=m,classical_choice=c)
