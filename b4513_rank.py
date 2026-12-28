"""Matched path-cost baselines and one shared small learned energy."""
import numpy as np
from b4513_grid import ROOT, CASES, save, digest, bank, shards
from b4513_data import pool
from b4513_motion import SCREENS, FEATURES, candidates

# First entry is the earlier Cartesian 0.08 cost, now including the supplied history.
GRID = [(mix,weight) for mix in (0.,.5,1.) for weight in (.08,0.,.02,.32,1.28,None)]
RIDGE = .02
BASE = ('sequential','dp','trim_speed','trim_dp','vote')
EXIT = np.arange(24)%2


def choose(energy,ok):
    """Minimize over retained states by exit. Prefer exit 0 at an exact tie."""
    table = np.where(ok,energy,np.inf).reshape(len(ok),12,2)
    label = table.min(1).argmin(1)
    route = table.argmin(1)[np.arange(len(ok)),label]
    return np.where(ok.any(1),2*route+label,-1).astype('i1')


def decision(path,fallback):
    return np.where(path<0,fallback,path%2).astype('i1')


def cost(x,config):
    mix,w = config
    speed = (1-mix)*x[...,0]+mix*x[...,2]
    change = (1-mix)*x[...,1]+mix*x[...,3]
    return change if w is None else speed+w*change


def choose_cost(a,name,fallback):
    actual = a['truth']
    ok = candidates(a['cuts'],name)
    scores = []
    for item in GRID:
        path = choose(cost(a['features'],item),ok)
        pred = decision(path,fallback)
        err = ((actual!=pred)|(actual<0)).reshape(-1,len(CASES))
        scores.append([int(err.sum()),int(err.any(1).sum())])
    best = min(range(len(scores)),key=lambda k:(*scores[k],k))
    return dict(index=best,config=GRID[best],scores=scores)


def comparisons(a):
    """Matched preference examples, one unit of weight per informative input."""
    admitted = candidates(a['cuts'],'clear')
    target = admitted & a['intended']
    negative = admitted & (EXIT!=a['truth'][:,None])
    rows = np.flatnonzero(target.any(1)&negative.any(1))
    if not len(rows):
        raise ValueError('No informative development cases')
    pairs,weight = [],[]
    for i in rows:
        # Higher cost should go to the opposite identity.
        d = a['features'][i,negative[i]][:,None]-a['features'][i,target[i]][None]
        d = d.reshape(-1,len(FEATURES))
        pairs.append(d)
        weight.extend([1./len(d)]*len(d))
    return np.concatenate(pairs),np.asarray(weight)/len(rows),len(rows)


def fit_ranker(a):
    x,w,informative = comparisons(a)
    scale = np.maximum(np.sqrt(w@np.square(x)),1.e-10)
    x = x/scale
    beta = np.zeros(x.shape[1])

    def loss(b):
        return float(w@np.logaddexp(0,-x@b)+RIDGE*.5*(b@b))

    for i in range(80):
        q = np.exp(-np.logaddexp(0,x@beta))
        grad = RIDGE*beta-x.T@(w*q)
        if abs(grad).max()<1.e-10:
            break
        hess = RIDGE*np.eye(x.shape[1])+x.T@((w*q*(1-q))[:,None]*x)
        step = np.linalg.solve(hess,grad)
        rate = 1.
        current = loss(beta)
        while loss(beta-rate*step)>current-1.e-4*rate*(grad@step) and rate>1.e-8:
            rate *= .5
        beta -= rate*step
    if not np.isfinite(beta).all() or np.max(np.abs(grad))>1.e-7:
        raise ArithmeticError('Ranker did not converge')
    return dict(pairs=len(x),informative_cases=informative,scale=scale.tolist(),
                beta=beta.tolist(),coefficient=(beta/scale).tolist(),ridge=RIDGE,
                iterations=i+1,gradient_max=float(abs(grad).max()),loss=loss(beta))


def rank(a,model):
    """No use of evaluation targets, family labels, fault location or mask."""
    f = a['features']
    fallback = a['controls'][:,3]
    routes,answers = {},{}
    for i,name in enumerate(BASE):
        answers[name] = a['controls'][:,i]
    speed = cost(f,model['speed']['config'])
    learned = f@np.asarray(model['ranker']['coefficient'])
    calibrated = cost(f,model['full']['config'])
    for name in SCREENS:
        ok = candidates(a['cuts'],name)
        for tag,e in [('dp_',speed),('rank_',learned)]:
            key = tag+name
            routes[key] = choose(e,ok)
            answers[key] = decision(routes[key],fallback)
        if name=='speed':
            fallback = answers['dp_speed']
    for tag,e in [('matched',calibrated),('cartesian',cost(f,GRID[0]))]:
        for name in ('speed','clear','full'):
            key = tag+'_'+name
            routes[key] = choose(e,candidates(a['cuts'],name))
            answers[key] = decision(routes[key],fallback)
    return answers,routes


def fit():
    a = pool('fit')
    ranker = fit_ranker(a)
    del a
    selection = pool('select')
    previous = selection['controls'][:,3]
    speed = choose_cost(selection,'speed',previous)
    route = choose(cost(selection['features'],speed['config']),candidates(selection['cuts'],'speed'))
    full = choose_cost(selection,'full',decision(route,previous))
    files = [ROOT/'design.npz']+[bank(split,law,j) for split in ('fit','select')
            for law in ('R','B') for j in shards(split,law)]
    return dict(grid=GRID,speed=speed,full=full,features=FEATURES,ranker=ranker,
                sha256={f.relative_to(ROOT).as_posix():digest(f) for f in files})


if __name__=='__main__':
    model = fit()
    save(ROOT/'model.json',model)
    print('preference pairs',model['ranker']['pairs'])
    for key in ('speed','full'):
        z = model[key]
        print(key,z['config'],z['scores'][z['index']])
