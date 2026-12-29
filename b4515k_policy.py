"""Estimate a common angular error from four past camera pairs. No true state as input."""
import numpy as np
from b4514_evidence import readings
from b4515h_policy import read,select_camera
from b4515i_bank import prefix
from b4515j_edge import patches,refine
from b4515k_spec import (STATES,WEIGHT,SPREAD,ACTIVE,LATENT,DEV)


def instrument(gray,meta,meter):
    """Measure camera 0 minus camera 1 before clipping. Last slot is entry."""
    p=prefix(gray,meta)
    z=read(select_camera(p,np.r_[0:5,4,4,4,4]))
    n=len(gray)
    if not np.isfinite(z['center']).all():
        raise ValueError('Missing center in prefix')
    c=z['center'][:,:5]
    v=c[:,:4,1]-c[:,:4,0]
    phi=np.arctan2(v[...,1],v[...,0])
    step=(np.diff(phi,axis=1)+np.pi/2)%np.pi-np.pi/2
    b=step@np.array([1.2,1.6,1.2])
    measured=readings(z,meter)[:,4,8]
    edge=np.empty((n,5,8))
    for t in range(5):
        for i in range(0,n,8):
            sl=slice(i,i+8)
            pos=refine(*patches(gray[sl,t],meta['hom'][sl],c[sl,t]))+c[sl,t,None,None]
            vec=pos[:,:,:,1]-pos[:,:,:,0]
            u,w=vec[:,:,0],vec[:,:,1]
            d=np.arctan2(w[...,0]*u[...,1]-w[...,1]*u[...,0],(u*w).sum(-1))
            edge[sl,t]=(d+np.pi/2)%np.pi-np.pi/2
    diff=np.concatenate([z['diff'][:,:5],edge],axis=-1)
    lag=.375*meta['polarity']*meta['width']
    if diff.shape!=(n,5,16) or not np.isfinite(diff).all() or not (abs(lag)>0).all():
        raise ValueError('Invalid camera measurements')
    return dict(diff=diff,b=b,lag=lag,meter=measured)


def evidence(obs):
    if set(obs)!={'diff','lag','b','meter'}:
        raise ValueError('Only chronological measurements allowed')
    d,lag,b=obs['diff'],obs['lag'],obs['b']
    n=len(b)
    if d.shape!=(n,5,16) or lag.shape!=(n,5) or b.shape!=(n,) or obs['meter'].shape!=(n,):
        raise ValueError('Expected five pairs for each single history')
    if not all(np.isfinite(a).all() for a in obs.values()) or (abs(lag)<.007).any():
        raise ValueError('Invalid observations')
    g=np.where(b<0,-1.,1.)/np.maximum(.4,abs(b))
    r=d[:,:4]-lag[:,:4,None]*b[:,None,None]
    return g,r,g/lag[:,4]


def fit(obs):
    """Equal mass per development group. Both early phases can differ within one group."""
    g,r,alpha=evidence(obs)
    assert r.shape==(2*DEV,4,16)
    mean=r.mean(1)
    # The two observed phase offsets share one group and receive half weight each.
    matrix=(mean[:DEV].T@mean[:DEV]+mean[DEV:].T@mean[DEV:])/(2*DEV)
    v=np.linalg.solve(matrix+np.eye(16)*.1*np.trace(matrix)/16,np.ones(16))
    w=v/v.sum()
    x=alpha[:,None]*np.column_stack([obs['diff'][:,4],mean@w])
    mu=x.reshape(2,DEV,17).mean(1)
    y=x-np.repeat(mu,DEV,0)
    covariance=y.T@y/len(y)+np.diag(x.var(0))*.10
    assert np.linalg.eigvalsh(covariance)[0]>0
    return dict(weights=w.tolist(),average=mu.tolist(),covariance=covariance.tolist())


def marginal(x,alpha,fit,prior=WEIGHT,linear=False):
    """Joint log densities for early and late. Evaluate all candidate states, never select by truth."""
    n,p=x.shape
    if p not in (16,17) or alpha.shape!=(n,):
        raise ValueError('Bad dimension')
    mean=np.asarray(fit['average'])[:,:p]
    cov=np.asarray(fit['covariance'])[:p,:p]
    u=np.array([[now]*16+[past] for past,now in STATES.values()],float)[:,:p]
    var=(SPREAD*alpha)**2
    diff=x[:,None]-mean
    if linear:
        # Moment-matched single covariance, with the same data and priors.
        a=cov+var[:,None,None]*((u.T*prior)@u)
        z=np.linalg.solve(a,diff.transpose(0,2,1))
        return -.5*np.einsum('nki,nik->nk',diff,z)
    inv=np.linalg.inv(cov)
    buf=diff@inv
    common=np.sum(diff*buf,axis=2)
    denom=1+var[:,None]*np.sum((u@inv)*u,axis=1)
    adjusted=var[:,None,None]*(buf@u.T)**2/denom[:,None]
    joint=-.5*(common[:,:,None]-adjusted+np.log(denom[:,None]))
    # Omit log determinant of cov and normalization common to the two classes and all states.
    return joint


def posterior(joint,prior):
    """Class log odds and state probabilities, using equal timing priors."""
    p=np.asarray(prior)
    keep=p>0
    weighted=joint[:,:,keep]+np.log(p[keep])
    logits=np.logaddexp.reduce(weighted,axis=2)
    ll=np.logaddexp.reduce(weighted,axis=1)
    prob=np.zeros((len(joint),4))
    prob[:,keep]=np.exp(ll-np.logaddexp.reduce(ll,axis=1)[:,None])
    return logits[:,1]-logits[:,0],prob


def previous(obs,g,bias,legacy,tag='fisher16'):
    """A shift in radians is removed before lag normalization and clipping."""
    model=legacy['models']['union']
    w=np.asarray(model['weights'][model['order'].index(tag[:-2])])
    d=obs['diff'][:,4]-np.asarray(bias).reshape(-1,1)
    x=np.clip(d/obs['lag'][:,4,None],-2.,2.)*g[:,None]
    return x@w-legacy['thresholds'][tag]['cut']


def schedule(obs,fit,legacy,cut):
    """Each row can only see its own five observations, fixed parameters and cutoffs."""
    g,r,alpha=evidence(obs)
    h=r.mean(1)@np.asarray(fit['weights'])
    corrections=[r.mean((1,2)),np.median(r,axis=(1,2)),r[:,:,5+8].mean(1),h]
    x=alpha[:,None]*np.column_stack([obs['diff'][:,4],h])
    joint=marginal(x,alpha,fit)
    full,states=posterior(joint,WEIGHT)
    one=marginal(x,alpha,fit,linear=True)
    instant=posterior(marginal(x[:,:16],alpha,fit),WEIGHT)[0]
    stable=posterior(joint,[.5,.5,0,0])[0]
    margin=[previous(obs,g,0.,legacy,k) for k in ['fisher16','point16','center16']]
    margin.extend([g*obs['meter']-cut,abs(obs['meter'])-.4])
    margin.extend(previous(obs,g,b,legacy) for b in corrections)
    margin.extend([full,one[:,1]-one[:,0],instant,stable])
    values=np.column_stack(margin)
    if not np.isfinite(values).all() or values.shape!=(len(g),len(ACTIVE)-3):
        raise ValueError('Incomplete scheduling')
    decision=np.column_stack([np.tile(np.arange(3,dtype='i1'),(len(g),1)),1+(values>=0).astype('i1')])
    return dict(choices=decision,offset=np.column_stack(corrections),margins=values,state_prob=states,
                conditional_margin=joint[:,1]-joint[:,0])
