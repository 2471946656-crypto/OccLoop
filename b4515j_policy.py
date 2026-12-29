"""Four estimators on identical input channels, including midpoint-regularized paired ranking."""
import numpy as np
from b4515i_policy import cutoff, newton, optical, schedule as old_schedule, cues
from b4515j_spec import ACTIVE, EDGE, NEW, FITS, STRONG, FLAT, DEV


def anchored(e,d):
    """Logistic ranking with a penalty on the centered pair scores."""
    x=d-e
    middle=(e+d)*.5
    close=middle.T@middle/len(e)+.05*np.eye(e.shape[1])
    def loss(w):
        return .5*w@close@w + np.logaddexp(0.,-x@w).mean()
    w=np.zeros(e.shape[1])
    for iteration in range(61):
        q=np.exp(-np.logaddexp(0.,x@w))
        g=close@w-x.T@q/len(x)
        if np.max(abs(g))<1.e-11:
            return w,dict(objective=float(loss(w)),iterations=iteration,gradient=float(abs(g).max()))
        h=close+(x.T*(q*(1-q)))@x/len(x)
        direction=np.linalg.solve(h,g)
        step=1.
        while loss(w-step*direction)>loss(w)+1.e-14:
            step*=.5
            if step<1.e-10:
                raise ArithmeticError('Nondecreasing objective')
        w-=step*direction
    raise ArithmeticError('First-order conditions not satisfied')


def family(x):
    if x.shape[0]!=2*DEV or x.shape[1] not in (8,16):
        raise ValueError('Expected paired development histories')
    mu=x.mean(0)
    scale=x.std(0).clip(min=1.e-8)
    e,d=np.split((x-mu)/scale,2)
    diff=d-e
    scatter=sum((v-v.mean(0)).T@(v-v.mean(0)) for v in (e,d))/len(x)
    fisher=np.linalg.solve(scatter+.10*np.eye(x.shape[1]),diff.mean(0))
    point,log=newton(np.column_stack([np.vstack([-e,d]),np.repeat([-1.,1.],DEV)]),True)
    paired,pair=newton(diff,False)
    center,anchor=anchored(e,d)
    weights=np.stack([fisher,point[:-1],paired,center])/scale
    return dict(weights=weights.tolist(),order=FITS,mean=mu.tolist(),scale=scale.tolist(),
                point=log,paired=pair,center=anchor,intercept=float(point[-1]))


def matrix(x):
    if x.ndim!=2 or x.shape[1]!=21 or not np.isfinite(x).all():
        raise ValueError('The policy requires the 21 camera measurements')
    slope=x[:,11]
    g=np.where(slope>=0,1.,-1.)/np.maximum(.4,abs(slope))
    return np.column_stack([optical(x[:,:13]),x[:,13:]*g[:,None]])


def predict(f,x):
    if f['order']!=FITS:
        raise ValueError('Unexpected weight order')
    return np.einsum('ni,ki->nk',x,np.asarray(f['weights']))


def ramp_scores(inputs,models):
    x=matrix(inputs)
    edge=x[:,8:]
    return np.column_stack([edge,np.median(edge,axis=1),predict(models['base'],x[:,:8])[:,-1],
                            predict(models['edge'],edge),predict(models['union'],x)])


def flat_scores(inputs,models):
    z=matrix(inputs)
    controls=cues(inputs[:,:13])
    return np.column_stack([z,abs(z),predict(models['signed'],z),predict(models['absolute'],abs(z)),
                            controls[:,22],controls[:,11],controls[:,0]])


def thresholds(z,names):
    assert z.shape==(2*DEV,len(names))
    return {name:cutoff(*np.split(z[:,i],2)) for i,name in enumerate(names)}


def fit(ramp,flat,old):
    if ramp.shape!=flat.shape or ramp.shape!=(2,DEV,21):
        raise ValueError('Only paired development data allowed')
    a,b=[v.reshape(2*DEV,21) for v in (ramp,flat)]
    x,y=matrix(a),matrix(b)
    models=dict(base=family(x[:,:8]),edge=family(x[:,8:]),union=family(x),
                signed=family(y),absolute=family(abs(y)))
    np.testing.assert_allclose(np.asarray(models['base']['weights'])[:3],old['weights'],
                               rtol=0,atol=1.e-12)
    table=thresholds(ramp_scores(a,models),NEW)
    other=thresholds(flat_scores(b,models),FLAT)
    err={k:v['errors'] for k,v in table.items()}
    err['classic']=old['thresholds'][old['classic']]['errors']
    edge=min(EDGE,key=err.get)
    err['edge_best']=err[edge]
    winner=min(STRONG,key=err.get)
    return dict(models=models,thresholds=table,flat=other,edge_best=edge,classic_best=winner,
                flat_best=min(FLAT,key=lambda name:other[name]['errors']))


def decisions(z,table,names):
    return 1+(z>=np.array([table[name]['cut'] for name in names])).astype('i1')


def ramp_clock(inputs,old,model):
    base=old_schedule(inputs[:,:13],old)
    z=ramp_scores(inputs,model['models'])
    added=decisions(z,model['thresholds'],NEW)
    values=np.column_stack([base,added])
    edge=values[:,ACTIVE.index(model['edge_best'])]
    all_but=np.column_stack([values,edge])
    result=np.column_stack([all_but,all_but[:,ACTIVE.index(model['classic_best'])]])
    assert result.shape==(len(inputs),len(ACTIVE)) and np.isin(result,[0,1,2]).all()
    return result


def flat_clock(inputs,model):
    z=flat_scores(inputs,model['models'])
    return decisions(z,model['flat'],FLAT)


def diagnostics(entry,uniform,old,model):
    # Learning and normalization tables are already fixed. Calls never share observations.
    return dict(choices=ramp_clock(entry,old,model),symmetric=ramp_clock(uniform,old,model),
                uniform=flat_clock(uniform,model))
