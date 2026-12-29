"""An exact angular reachable set, plus a conventional second-order Viterbi ranking."""
from itertools import combinations
import numpy as np
from b4516_schedule import masks
from b4516_spec import ALPHA,OMEGA,TIME,D,PLANS,COST

EPS=1.e-11
PENALTY=1.e12


def axis_of(center):
    vector=center[:,:,1]-center[:,:,0]
    if not np.isfinite(center).all() or (np.linalg.norm(vector,axis=-1)<1.e-8).any():
        raise ValueError('Missing stereo estimate')
    return np.arctan2(vector[...,1],vector[...,0])


def wrap(z):
    return (z+np.pi)%(2*np.pi)-np.pi


def omissions(t,d=D):
    """All subsets covered by one closed window, including no fault."""
    mid=range(1,len(t)-1)
    for k in range(len(t)-1):
        for v in combinations(mid,k):
            if len(v)<2 or t[v[-1]]-t[v[0]]<d:
                yield v


def triples(axis):
    """Three interleaved chains, majority of complete endpoint swaps."""
    votes=[]
    for start in (1,2,3):
        index=[0,*range(start,axis.shape[1]-1,3),axis.shape[1]-1]
        xy=axis[:,index]
        change=np.cos(np.diff(xy,axis=1))<0
        votes.append(change.sum(1)%2)
    return (np.sum(votes,axis=0)>=2).astype('i1')


def sign_matrix(n):
    # Consecutive sample intervals have a weakly signed increment.
    s=np.arange(n)[None]>=np.arange(1,n+1)[:,None]
    return np.concatenate([s,~s])


def lifts(angle,diff,alpha=ALPHA):
    """Propagate a real interval for every admissible lift. Keep disconnected pieces separate."""
    if np.max(OMEGA*diff+2*alpha)>=np.pi-5.e-10:
        raise ValueError('Use the general lift decoder on larger gaps')
    n=len(angle)
    step=sign_matrix(len(diff))
    rows=np.arange(n)
    z=angle[:,0]
    parity=np.zeros(n,'i1')
    low,high=z-alpha,z+alpha
    L,H=[np.repeat(x[:,None],len(step),1) for x in (low,high)]
    for j,dt in enumerate(diff):
        bound=OMEGA*dt+EPS
        # For either parity change at most one 2*pi representative can be within range.
        next_angle=angle[rows,j+1]
        jump=wrap(next_angle-angle[rows,j])
        delta=np.column_stack([jump,np.where(jump>0,jump-np.pi,jump+np.pi)])
        obs=z[:,None]+delta
        a=np.maximum(obs-alpha,low[:,None]-bound)
        b=np.minimum(obs+alpha,high[:,None]+bound)
        i,q=np.nonzero(a<=b)
        if not len(i):
            return np.zeros(n,'u1'),np.zeros(n,'u1')
        z=obs[i,q]
        low,high=a[i,q],b[i,q]
        rows=rows[i]
        parity=parity[i]^q.astype('i1')
        possible=L[i]<=H[i]
        L=np.maximum(z[:,None]-alpha,L[i]-np.where(step[:,j],0.,bound))
        H=np.minimum(z[:,None]+alpha,H[i]+np.where(step[:,j],bound,0.))
        L[~possible]=np.inf
    free=np.zeros(n,'u1')
    one=free.copy()
    np.bitwise_or.at(free,rows,(1<<parity).astype('u1'))
    good=(L<=H).any(1)
    np.bitwise_or.at(one,rows[good],(1<<parity[good]).astype('u1'))
    assert not (one&~free).any()
    return free,one


def certificate(y,t,alpha=ALPHA,d=D):
    """Only angular observations, no speed readout or learned output."""
    total=np.zeros(len(y),'u1')
    single=total.copy()
    for bad in masks(t,d,1):
        keep=[j for j in range(len(t)) if j not in bad]
        a,b=lifts(y[:,keep],np.diff(np.asarray(t)[keep])*TIME,alpha)
        total|=a
        single|=b
    return total,single


def rate_array(speed,slot,lit):
    """Geometry only, median, learned. Preserve both possible replies to one polarity check."""
    avg=np.median(speed[:,:,:8],axis=2)
    read=speed[:,:,8]
    out=np.stack([np.zeros_like(avg),avg,avg,read,read],axis=1)
    if lit:
        for j in (2,4):
            out[np.arange(len(slot)),j,slot]*=-1.
    else:
        out[:]=0
    return out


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
    cost=velocities**2*dt[None,:,None]+PENALTY*(abs(jumps)>OMEGA*dt[None,:,None]+2*alpha+EPS)
    weight=np.array([0,1,1,1,1])[None,:,None]*(2./len(speed[0,0]) if active else 0.)
    u=velocities[:,0]
    start=cost[:,0,None,:]+weight*(speed[:,:,0,None]-u[:,None])**2
    if history is not None:
        start+=.32*(u[:,None]-history[:,None,None])**2/(.25+dt[0])
    value=np.full((len(axis),5,2,2),np.inf)
    for bit in (0,1):
        value[:,:,bit,bit]=start[:,:,bit]
    for j in range(1,len(dt)):
        v=velocities[:,j]
        diff=.32*(v[:,None,:]-u[:,:,None])**2/(dt[j-1]+dt[j])
        pred=(u[:,:,None]+v[:,None,:])/2
        add=(diff+cost[:,j,None,:])[:,None]+weight[...,None]*(speed[:,:,j,None,None]-pred[:,None])**2
        nxt=(value[...,None]+add[:,:,None]).min(axis=3)
        value=np.stack([nxt[:,:,:,0],nxt[:,:,::-1,1]],axis=-1)
        u=v
    end=weight*(speed[:,:,-1,None]-u[:,None])**2
    return (value+end[:,:,None,:]).min(3)


def paths(y,t,speed,lit,history,alpha=ALPHA,d=D):
    scores=np.full((len(y),5,2),np.inf)
    for drop in omissions(t,d):
        keep=[j for j in range(len(t)) if j not in drop]
        dt=np.diff(np.asarray(t)[keep])*TIME
        cell=viterbi(y[:,keep],dt,speed[:,:,keep],lit,history,alpha)
        scores=np.minimum(scores,cell)
    assert np.isfinite(scores).all()
    legal=scores[:,0]<PENALTY/2
    assert ((scores<PENALTY/2)==legal[:,None,:]).all()
    return scores,legal[:,0].astype('u1')+2*legal[:,1].astype('u1')


def force(mask,parent):
    return np.where(np.isin(mask,[1,2])[:,None],mask[:,None].astype(int)-1,parent).astype('i1')


def decode(center,speed,clock,lit):
    return decode_grid(center,speed,PLANS[clock],lit)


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
                one=one,scores=scores,answer=decision)
