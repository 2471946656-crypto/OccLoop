"""Calibrate each temporal cue separately. No access to future images or clock labels at test."""
import numpy as np
from b4514_evidence import readings
from b4515h_policy import read, select_camera, PIXELS
from b4515i_spec import ABS_CLASSIC, CLASSIC, FIT, ACTIVE, MODELS, DEV


def observations(camera, meter):
    """Five measured exposures only. Repeat the entry at the unused slots of the meter."""
    if set(camera)!=set(PIXELS) or camera['counts'].shape[2:]!=(5,2):
        raise ValueError('Five stereo pairs and their metadata required')
    n,w = camera['counts'].shape[:2]
    m = read(select_camera(camera, np.r_[0:5,4,4,4,4]))
    z = readings(m,meter)[:,4,:]
    vector = m['center'][:,:5,1]-m['center'][:,:5,0]
    raw = np.arctan2(vector[:,:,1],vector[:,:,0])
    step = (np.diff(raw,axis=1)+np.pi/2)%np.pi-np.pi/2
    phi = np.cumsum(np.column_stack([np.zeros(len(raw)),step]),axis=1)
    slope = phi[:,:4] @ np.array([-1.2,-.4,.4,1.2])
    predicted = phi[:,:4].mean(1)+.625*slope
    x = np.column_stack([z[:,8], z[:,:8], np.median(z[:,:8],axis=1),
                         4*step[:,-1], slope, phi[:,4]-predicted])
    if x.shape!=(n*w,13) or not np.isfinite(x).all():
        raise ValueError('Missing prefix measurement')
    return x.reshape(n,w,13)


def cues(x):
    if x.ndim!=2 or x.shape[1]!=13 or not np.isfinite(x).all():
        raise ValueError('Expected finite prefix features')
    rate,b,residual = x[:,:11],x[:,11],x[:,12]
    g = np.where(b>=0.,1.,-1.)/np.maximum(abs(b),.4)
    return np.column_stack([abs(rate), rate*g[:,None], 1+residual*g/.017])


def optical(x):
    """Eight direction-aligned classical blur readings. No optical fit or phase lag."""
    return cues(x)[:,12:20]


def cutoff(early, late):
    """Low values choose early. Explicitly include constant decisions."""
    v = np.unique(np.r_[early,late])
    t = np.r_[v[0]-1., (v[1:]+v[:-1])/2, v[-1]+1.]
    loss = len(early)-np.searchsorted(np.sort(early),t)+np.searchsorted(np.sort(late),t)
    center = (early.mean()+late.mean())/2
    j = np.lexsort((t,abs(t-center),loss))[0]
    return dict(cut=float(t[j]),errors=int(loss[j]))


def newton(z, intercept):
    """Rows encode signed margins, so the target is always +1."""
    penalty = np.full(z.shape[1],.05)
    if intercept:
        penalty[-1] = 0.
    def loss(v):
        return np.logaddexp(0.,-z@v).mean()+.5*np.dot(penalty,v*v)
    v = np.zeros(z.shape[1])
    for i in range(61):
        p = np.exp(-np.logaddexp(0.,z@v))
        grad = penalty*v - z.T@p/len(z)
        if abs(grad).max()<1.e-11:
            return v, dict(iterations=i, gradient=float(abs(grad).max()), objective=float(loss(v)))
        h = (z.T*(p*(1-p)))@z/len(z) + np.diag(penalty)
        delta = np.linalg.solve(h,grad)
        scale = 1.
        while loss(v-scale*delta)>loss(v)+1.e-14:
            scale *= .5
            if scale<1.e-10:
                raise ArithmeticError('Line search')
        v = v-scale*delta
    raise ArithmeticError('Gradient tolerance')


def heads(x):
    # x has two rows of groups in the same physical order, E then D.
    y = optical(x.reshape(-1,13))
    center = y.mean(0)
    scale = np.maximum(y.std(0),1.e-8)
    e,d = np.split((y-center)/scale,2)
    within = np.concatenate([a-a.mean(0) for a in [e,d]])
    fisher = np.linalg.solve(within.T@within/len(y)+.10*np.eye(8),d.mean(0)-e.mean(0))
    point,plain = newton(np.vstack([np.column_stack([-e,-np.ones(len(e))]),
                                    np.column_stack([d,np.ones(len(d))])]),True)
    paired,matched = newton(d-e,False)
    weights = np.stack([fisher,point[:8],paired])/scale
    # All constant offsets are absorbed by each calibrated threshold.
    return dict(weights=weights.tolist(),heads=MODELS,mean=center.tolist(),scale=scale.tolist(),
                intercept=float(point[-1]),point=plain,paired=matched)


def scores(x,model):
    if model['heads']!=MODELS:
        raise ValueError('Head order')
    return np.column_stack([cues(x),optical(x)@np.asarray(model['weights']).T])


def calibrate(x):
    if x.shape!=(2,DEV,13):
        raise ValueError('The registered development block is required')
    model = heads(x)
    a,b = np.split(scores(x.reshape(-1,13),model),2)
    assert a.shape==(DEV,len(FIT))
    table = {k:cutoff(a[:,j],b[:,j]) for j,k in enumerate(FIT)}
    def lowest(options):
        return min(options,key=lambda name:table[name]['errors'])
    model.update(thresholds=table,absbest=lowest(ABS_CLASSIC),classic=lowest(CLASSIC))
    return model


def schedule(x,model):
    """Return actual clock indices. Each row depends only on its own five photographs."""
    if set(FIT)!=set(model['thresholds']):
        raise ValueError('All cutoffs must be locked')
    inherited = 1+(abs(x[:,:11])>=.40).astype('i1')
    fixed = np.tile(np.arange(3,dtype='i1'),(len(x),1))
    base = np.column_stack([inherited[:,0], fixed, inherited[:,1:]])
    t = np.array([model['thresholds'][k]['cut'] for k in FIT])
    calibrated = 1+(scores(x,model)>=t).astype('i1')
    best = calibrated[:,[FIT.index(model[k]) for k in ('absbest','classic')]]
    result = np.column_stack([base,calibrated,best])
    assert result.shape==(len(x),len(ACTIVE))
    return result


def diagnostics(x,flat,model):
    if x.shape!=flat.shape:
        raise ValueError('Each alternative must be evaluated separately')
    flip = x.copy()
    flip[:,:10] *= -1
    return dict(choices=schedule(x,model),symmetric=schedule(flat,model),inverted=schedule(flip,model))
