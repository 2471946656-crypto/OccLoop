"""Lexicographic cost for the strengthened DP. Ordered pairs are (violations, residual).

The old 1e12 offset resolved a forced reply differently in the independent check
of one diagnostic group. Minimize violations first. Never add them to the energy.
NumPy uses lexicographic order for the minimum of complex numbers. We use its
real and imaginary components solely to store two doubles, with addition and
minimum only. Save the two components explicitly. Angles and claims unchanged.
"""
import numpy as np
from b4516_dp import (OMEGA,TIME,ALPHA,D,EPS,axis_of,rate_array,wrap,force,
                       certificate,omissions,triples,COST)


def viterbi(axis,dt,speed,active,history,alpha=ALPHA):
    """Min cost for each endpoint parity. DP states are parity and most recent flip.

    Each edge has two signed angular-speed hypotheses. An angular cap is checked
    independently on each edge, without joining the uncertainty intervals.
    """
    if not (OMEGA*dt+2*alpha<np.pi).all():
        raise ValueError('Too long an individual retained interval')
    a=wrap(np.diff(axis,axis=1))
    jumps=np.stack([a,np.where(a>0,a-np.pi,a+np.pi)],2)
    velocities=jumps/dt[None,:,None]
    cost=(abs(jumps)>OMEGA*dt[None,:,None]+2*alpha+EPS)+1j*(velocities**2*dt[None,:,None])
    weight=1j*np.array([0,1,1,1,1])[None,:,None]*(2./len(speed[0,0]) if active else 0.)
    u=velocities[:,0]
    start=cost[:,0,None,:]+weight*(speed[:,:,0,None]-u[:,None])**2
    if history is not None:
        start+=.32j*(u[:,None]-history[:,None,None])**2/(.25+dt[0])
    value=np.full((len(axis),5,2,2),np.inf,np.complex128)
    for bit in (0,1):
        value[:,:,bit,bit]=start[:,:,bit]
    for j in range(1,len(dt)):
        v=velocities[:,j]
        diff=.32j*(v[:,None,:]-u[:,:,None])**2/(dt[j-1]+dt[j])
        pred=(u[:,:,None]+v[:,None,:])/2
        add=(diff+cost[:,j,None,:])[:,None]+weight[...,None]*(speed[:,:,j,None,None]-pred[:,None])**2
        nxt=(value[...,None]+add[:,:,None]).min(axis=3)
        value=np.stack([nxt[:,:,:,0],nxt[:,:,::-1,1]],axis=-1)
        u=v
    end=weight*(speed[:,:,-1,None]-u[:,None])**2
    return (value+end[:,:,None,:]).min(3)


def paths(y,t,speed,lit,history,alpha=ALPHA,d=D):
    scores=np.full((len(y),5,2),np.inf,np.complex128)
    for drop in omissions(t,d):
        keep=[j for j in range(len(t)) if j not in drop]
        dt=np.diff(np.asarray(t)[keep])*TIME
        cell=viterbi(y[:,keep],dt,speed[:,:,keep],lit,history,alpha)
        scores=np.minimum(scores,cell)
    assert np.isfinite(scores).all()
    legal=scores[:,0].real==0
    assert ((scores.real==0)==legal[:,None,:]).all()
    return scores,legal[:,0].astype('u1')+2*legal[:,1].astype('u1')


def force(mask,parent):
    return np.where(np.isin(mask,[1,2])[:,None],mask[:,None].astype(int)-1,parent).astype('i1')


def decode_grid(center,speed,timeline,lit,alpha=ALPHA,d=D):
    """Exactly nine stereo measurements and one clock. No group, hidden pose or corruption data."""
    n=len(center)
    if center.shape!=(n,9,2,2) or speed.shape!=(n,9,9) or not np.isfinite(speed).all():
        raise ValueError('Nine observed stereo estimates required')
    origin=timeline.index(0)
    axis=axis_of(center)
    history=None
    if origin:
        v=np.diff(axis[:,:origin+1],axis=1)
        prior=.5*wrap(2*v)/(TIME*np.diff(timeline[:origin+1]))
        history=np.median(prior,axis=1).clip(-OMEGA,OMEGA)
    ticks=timeline[origin:]
    y=axis[:,origin:]
    recorded=speed[:,origin:]
    slot=np.abs(recorded[:,1:,8]).argmax(axis=1)+1
    rates=rate_array(recorded,slot,lit)
    scores,pairwise=paths(y,ticks,rates,lit,history,alpha,d)
    feasible,one=certificate(y,ticks,alpha,d)
    assert not (feasible&~pairwise).any() and not (one&~feasible).any()
    raw=scores.argmin(axis=2).astype('i1')
    geo=np.repeat(raw[:,:1],2,axis=1)
    measured=raw[:,1:3]
    learned=raw[:,3:]
    preferred=force(one,learned)
    final=force(feasible,preferred)
    vote=np.repeat(triples(y)[:,None],2,axis=1)
    assert COST==['geometry_dp','median_dp','meter_dp','one_dp','interval_dp','majority']
    decision=np.stack([geo,measured,learned,preferred,final,vote],axis=1)
    if not lit:
        assert (geo==measured).all() and (geo==learned).all()
    return dict(axis=axis,query=slot.astype('i1')+origin,pairwise=pairwise,feasible=feasible,
                one=one,scores=np.stack([scores.real,scores.imag],-1),answer=decision)
