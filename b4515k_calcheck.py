"""Development-only estimator verification and explicit covariance solves for new measurements."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
import b4515j_calcheck as earlier

ROOT=Path(__file__).resolve().parent/'b45'/'registration'
CAL='dad3e690ff18c8ad12defe3ccf287c0960158906f4f99edf46973d6c7fe59248'
same=np.testing.assert_array_equal
close=earlier.close
CLOCKS=['N','A','B','fisher16','point16','center16','aligned_fit','learned','mean','median','plane',
        'fitted','mix','linear','instant','persistent','true_bias','true_state','oracle']
W=np.array([.45,.45,.05,.05])
NOW=np.array([0,1,1,0])
PAST=np.array([0,1,0,1])


def inputs(z):
    r=z['diff'][:,:4] - np.einsum('ij,i->ij',z['lag'][:,:4],z['b'])[...,None]
    b=z['b']
    scale=1/np.where(b>=0,b.clip(min=.4),b.clip(max=-.4))
    return r,scale


def model():
    digest=(ROOT/'calibration.json').read_bytes()
    assert sha256(digest).hexdigest()==CAL
    doc=json.loads(digest)
    assert doc['legacy']==earlier.CAL and doc['aligned']==earlier.old.CAL
    for p,h in doc['sha256'].items():
        assert sha256((ROOT/p).read_bytes()).hexdigest()==h
    return doc['model']


def check():
    fit=model()
    with np.load(ROOT/'development.npz') as f:
        z=dict(f)
    with np.load(earlier.old.ROOT/'design.npz') as f:
        same(f['development_seed'],z['seed'])
    r,g=inputs(z)
    assert (r[:320]!=r[320:]).any((1,2)).all()
    raw=earlier.read()[0].reshape(640,21)
    close(z['b'],raw[:,11])
    close(z['meter'],raw[:,0])
    rates=z['diff'][:,4]/z['lag'][:,4,None]
    close(rates.clip(-2,2),np.column_stack([raw[:,1:9],raw[:,13:]]))
    a=r.sum(1)/4
    matrix=sum(np.outer(u,u) for u in a)/640
    penalty=np.diag(matrix).mean()/10
    # Independent KKT solve with a unit-response constraint.
    lhs=np.zeros((17,17))
    lhs[:16,:16]=matrix+np.eye(16)*penalty
    lhs[:16,16]=lhs[16,:16]=1
    w=np.linalg.solve(lhs,np.eye(17)[16])[:16]
    close(fit['weights'],w)
    x=np.hstack([rates*g[:,None],(g*(a@w)/z['lag'][:,4])[:,None]])
    m0,m1=np.split(x,2)
    close(fit['average'],[m0.mean(0),m1.mean(0)])
    common=sum(np.cov(t,rowvar=False,bias=True) for t in [m0,m1])/2
    common[np.diag_indices(17)]+=np.diag(np.cov(x,rowvar=False,bias=True))*.1
    close(common,fit['covariance'])
    assert np.linalg.eigvalsh(common).min()>0
    print('320 independent histories, calibration response and two-class moments checked.')
    return fit,z


def density(data,rho,fit):
    """Direct Cholesky factors. No inverse-covariance update or determinant identity."""
    n,p=data.shape
    means=np.array(fit['average'])[:,:p]
    cov=np.asarray(fit['covariance'])[:p,:p]
    modes=np.hstack([np.tile(NOW[:,None],(1,16)),PAST[:,None]])[:,:p]
    add=np.einsum('ki,kj->kij',modes,modes)
    coeff=np.sum(add*W[:,None,None],axis=0)
    log=[]
    for extra in [*add,coeff]:
        a=cov+(rho*.006)[:,None,None]**2*extra
        l=np.linalg.cholesky(a)
        v=np.linalg.solve(l,(data[:,None]-means).transpose(0,2,1))
        value=-.5*(v**2).sum(1)-np.log(np.diagonal(l,axis1=1,axis2=2)).sum(1)[:,None]
        log.append(value)
    joint=np.stack(log[:4],-1)
    logits=np.logaddexp.reduce(joint+np.log(W),axis=-1)
    diff=lambda v:v[:,1]-v[:,0]
    state=np.exp(joint-joint.max((1,2),keepdims=True)).sum(1)*W
    state/=state.sum(1)[:,None]
    stable=np.logaddexp(joint[:,:,0],joint[:,:,1])
    return diff(logits),diff(log[4]),diff(stable),state,diff(joint)


def calculate(z,fit,old,cut):
    r,g=inputs(z)
    w=np.array(fit['weights'])
    h=np.sum(r*w,axis=2).mean(1)
    beta=np.stack([r.mean(2).mean(1),np.median(r.reshape(len(g),64),axis=1),r[:,:,13].mean(1),h],1)
    alpha=g/z['lag'][:,4]
    d=z['diff'][:,4]
    x=np.hstack([d,h[:,None]])*alpha[:,None]
    full,lin,persist,state,conditional=density(x,alpha,fit)
    instant=density(x[:,:16],alpha,fit)[0]
    def original(k,bias):
        row=old['models']['union']['order'].index(k[:-2])
        a=old['models']['union']['weights'][row]
        rate=(d-bias)/z['lag'][:,4,None]
        return g*np.sum(np.clip(rate,-2,2)*a,axis=1)-old['thresholds'][k]['cut']
    a=[original(k,0.) for k in CLOCKS[3:6]]
    a.extend([g*z['meter']-cut,abs(z['meter'])-.4])
    a.extend(original('fisher16',column[:,None]) for column in beta.T)
    delta=np.column_stack([*a,full,lin,instant,persist])
    clock=np.column_stack([np.tile([0,1,2],(len(x),1)),np.where(delta<0,1,2)])
    return dict(choices=clock,margins=delta,offset=beta,state_prob=state,conditional_margin=conditional)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    check()
