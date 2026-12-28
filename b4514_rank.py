"""Full-history DP controls and a small polarity-sensitive path model.

Each energy is a deterministic function of an observed packet and an
admissible path. Labels are supplied only to calibration and training.
"""
from itertools import product
import numpy as np
from b4513_rank import GRID, cost
from b4514_evidence import MOMENTS, readings
from b4514_packets import REMOVED

FROZEN = (9,1,1000.)
GEO = ([(i,0,0.) for i in range(len(GRID))]+
       list(product(range(len(GRID)),(1,2),(1.,10.,100.,1000.)))+[(0,1,None),(0,2,None)])
PENALTIES = ('rate','robust','direction','integral','sign')
STRENGTH = (.02,.20,2.,20.,200.,None)
ORDER = np.r_[np.arange(0,24,2),np.arange(1,24,2)]
MODES = ('linear','residual')
METHODS = ('trimmed','old_reversal','selected_position','analytic',
           'classical_direction','shared_direction','learned','erased','reversed','skip_meter')


def choose(p,energy):
    """Exact minimization over full path states, ties by exit then path index."""
    if len(energy) and not np.isfinite(energy).all():
        raise ArithmeticError('Nonfinite retained cost')
    tab = p['index'][:,ORDER]
    costs = np.r_[energy,np.inf][tab]
    route = np.where((tab>=0).any(1),ORDER[np.argmin(costs,1)],-1)
    prediction = np.where(route<0,p['fallback'],route%2)
    return prediction.astype('i1'),route.astype('i1')


def geometry(p,choice):
    index,kind,weight = choice
    z = cost(p['features'],GRID[index])
    if not kind:
        return z
    term = p['scale']*p['features'][:,16+kind]
    return term if weight is None else z+weight*term


def comparison(y,out):
    err = (out!=y)|(y<0)
    return int(err.sum())


def select_geometry(p,y):
    errors = [comparison(y,choose(p,geometry(p,c))[0]) for c in GEO]
    plain = int(np.argmin(errors[:len(GRID)]))
    best = int(np.argmin(errors))
    return dict(plain=GEO[plain],best=GEO[best],counts=errors,grid=GEO)


def observed(p,z,skip):
    # The signed measurement is invariant to a constant rotation of both disks.
    # In the skip ablation use it only where position is also retained.
    v = z[p['row'],5:]
    keep = np.ones_like(v)
    if skip:
        keep[np.arange(len(v)),REMOVED[p['col']]-1] = 0.
    return v*keep,keep


def penalties(p,z,skip):
    actual,keep = observed(p,z,skip)
    expected = p['local']
    norm = keep.sum(1)
    def average(x):
        return (x*keep).sum(1)/norm
    return np.stack([average((actual-expected)**2),
                     average(np.sqrt(1.+(actual-expected)**2)-1.),
                     -average(np.tanh(actual)*np.tanh(expected)),
                     (average(actual)-p['net'])**2,
                     -average(actual)*np.sign(p['net'])],axis=1)


def calibrate(p,z,y,base,sensors):
    """DP can ignore direction, use it alone, or add it to a geometric energy."""
    bases = [c for j,c in enumerate(base) if c not in base[:j]]
    energies = [geometry(p,c) for c in bases]
    table = []
    def evaluate(index,variant,skip,item,weight,energy):
        err = comparison(y,choose(p,energy)[0])
        table.append([index,variant,int(skip),item,weight,err])
    for i,c in enumerate(energies):
        evaluate(i,-1,False,-1,0.,c)
    for sensor,skip in product(sensors,(False,True)):
        penalty = penalties(p,z[:,:,sensor],skip)*p['scale'][:,None]
        for k in range(len(PENALTIES)):
            for w in STRENGTH:
                if w is None:
                    evaluate(0,sensor,skip,k,w,penalty[:,k])
                else:
                    for i,c in enumerate(energies):
                        evaluate(i,sensor,skip,k,w,c+w*penalty[:,k])
    best = min(range(len(table)),key=lambda j:table[j][-1])
    return dict(bases=bases,options=table,selected=table[best],index=best)


def selected(p,z,model):
    i,q,skip,k,w,_ = model['selected']
    base = geometry(p,model['bases'][i])
    if q<0:
        return base
    pen = p['scale']*penalties(p,z[:,:,q],skip)[:,k]
    return pen if w is None else base+w*pen


def components(p,signals,skip):
    """Map candidate direction, endpoint rotation and meter agreement to a path cost."""
    velocity = signals[:,:,-1]
    a,keep = observed(p,velocity,skip)
    b = p['local']
    g = p['net'][:,None]
    z = np.sign(g)
    raw = signals[p['row'],5:,0]*keep
    q = np.std(signals[p['row'],5:,:-1],axis=2)
    weight = 1./(1.+q)
    terms = [a*b,a*z,a*g,np.tanh(a)*np.tanh(b),
             a*z*weight,raw*z,np.abs(a-b)*keep,(a-b)**2*keep]
    mean = a.sum(1)/keep.sum(1)
    global_features = np.column_stack([mean*p['net'],mean*np.sign(p['net']),
                                       (mean-p['net'])**2,(a*weight).sum(1)*np.sign(p['net'])])
    return np.column_stack([p['features'],*terms,global_features])


def training_pairs(p,truth):
    """One unit of total weight per packet with two possible exits."""
    expected = truth['intended']
    y = truth['truth']
    ix = p['index']
    positive = np.where(expected,ix,-1)
    negative = np.where(y[:,None]!=np.arange(24)%2,ix,-1)
    groups = np.flatnonzero((positive.max(1)>=0)&(negative.max(1)>=0)&(y>=0))
    left,right,weight = [],[],[]
    for i in groups:
        true = positive[i][positive[i]>=0]
        other = negative[i][negative[i]>=0]
        n = len(true)*len(other)
        left.extend(np.repeat(other,len(true)))
        right.extend(np.tile(true,len(other)))
        weight.extend([1./n]*n)
    return np.array(left,int),np.array(right,int),np.asarray(weight)/len(groups),len(groups)


def fit_rank(features,pairs,mode):
    """Full-batch pairwise logistic regression with an optional tanh residual."""
    left,right,w,groups = pairs
    if not groups:
        raise ValueError('No informative comparisons')
    mu = features.mean(0)
    std = features.std(0).clip(min=1.e-6)
    x = ((features-mu)/std).clip(-5.,5.)
    m = x.shape[1]
    k = 10 if mode=='residual' else 0
    gen = np.random.default_rng(451407)
    params = [np.zeros(m)]
    if k:
        params.extend([gen.normal(0,.15,(m,k)),np.zeros(k),gen.normal(0,.12,k)])
    mean = [np.zeros_like(v) for v in params]
    sq = [np.zeros_like(v) for v in params]
    rate = .015
    ridge = .004
    for step in range(1,241):
        energy = x@params[0]
        if k:
            h = np.tanh(x@params[1]+params[2])
            energy += h@params[3]
        margin = energy[left]-energy[right]
        weights = w*np.exp(-np.logaddexp(0.,margin))
        grad = (np.bincount(right,weights,minlength=len(x))-
                np.bincount(left,weights,minlength=len(x)))
        gradients = [x.T@grad]
        if k:
            back = grad[:,None]*params[3]*(1.-h*h)
            gradients.extend([x.T@back,back.sum(0),h.T@grad])
        for idx,(v,d) in enumerate(zip(params,gradients)):
            d += ridge*v
            mean[idx] = .9*mean[idx]+.1*d
            sq[idx] = .999*sq[idx]+.001*d*d
            v -= rate*(mean[idx]/(1.-.9**step))/(np.sqrt(sq[idx]/(1.-.999**step))+1.e-8)
    return dict(mode=mode,mean=mu.tolist(),scale=std.tolist(),epochs=step,ridge=ridge,
                inputs=groups,pairs=len(w),parameters=sum(v.size for v in params),
                weights=[v.tolist() for v in params])


def predict_rank(x,model):
    a = ((x-np.asarray(model['mean']))/np.asarray(model['scale'])).clip(-5.,5.)
    v = [np.asarray(w) for w in model['weights']]
    z = a@v[0]
    if model['mode']=='residual':
        z += np.tanh(a@v[1]+v[2])@v[3]
    return z


def decisions(p,obs,model):
    """Run all decisions with no knowledge of image arm, law, labels or release."""
    z = readings(obs,model['meter'])
    answers,routes = [p['trimmed']],[]
    def add(energy):
        a,r = choose(p,energy)
        answers.append(a)
        routes.append(r)
    add(geometry(p,FROZEN))
    add(geometry(p,model['geo']['best']))
    # Independent simple comparator. Total measured turn vs. candidate winding.
    add(penalties(p,z[:,:,0],False)[:,-1])
    for name in ('classical','shared'):
        add(selected(p,z,model[name]))
    for sign in (1.,0.,-1.):
        add(predict_rank(components(p,z*sign,False),model['learned']))
    add(predict_rank(components(p,z,True),model['skip_meter']))
    return np.column_stack(answers),np.column_stack(routes),z
