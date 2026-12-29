"""OccLoop B45.16: a nine-pair fixed-budget check of two unmarked planar discs.

Only for the documented simulation. The physical priors must be independently
established. A forced choice has no authority to merge two possible identities.
Raw observations are processed locally. Nothing actuates a camera or robot.
Built by b4516_export.py using the project's previously frozen direction meter.
"""
import argparse
import json
from itertools import combinations
import numpy as np

W=160
MOMENTS=('linear','root','square','trim','clip','half','soft','strong')
MEAN_LAG=.375
ALPHA=.12
D=25
OMEGA=1.7
TIME=.005
PENALTY=1.e12
COST=['geometry_dp','median_dp','meter_dp','one_dp','interval_dp','majority']


from math import floor,ceil,pi,isfinite,atan2,hypot
from numbers import Integral
import bisect

EPS=1.e-11


def integer(x,minimum):
    if isinstance(x,bool) or not isinstance(x,Integral) or x<minimum:
        raise ValueError('Integer out of range')
    return int(x)


def stamps(xs):
    y=tuple(integer(x,0) for x in xs)
    if len(y)<2 or y[0] or any(x>=z for x,z in zip(y,y[1:])):
        raise ValueError('Expected increasing integer ticks starting at zero')
    return y


def successors(xs,d):
    t=stamps(xs)
    step=integer(d,1)
    m=len(t)-2
    return tuple(bisect.bisect_left(t,t[j]+step,j+1,m+1) for j in range(1,m+1))


def touched(f,b):
    """First remaining index after letting the two explanations spend all bursts."""
    f=tuple(f)+(len(f)+1,)
    k=2*integer(b,0)
    answer=[]
    for i in range(1,len(f)+1):
        j=i
        for _ in range(min(k,len(f))):
            j=f[j-1]
        answer.append(j)
    return answer


def worst(xs,d,b=1):
    t=stamps(xs)
    f=successors(t,d)
    spans=touched(f,b)
    length,i,j=max((t[k]-t[a],a,k) for a,k in enumerate(spans))
    starts=[]
    u=i+1
    while u<j:
        starts.append(t[u])
        u=f[u-1]
    return dict(gap=length,left=t[i],right=t[j],windows=starts)


def params(H,m,d,b,minimum):
    H,m,d,b,minimum=integer(H,1),integer(m,0),integer(d,1),integer(b,0),integer(minimum,1)
    if H<(m+1)*minimum:
        raise ValueError('Physical timing grid is too short')
    return H,m,d,b,minimum


def formula(H,m,d,b=1,minimum=1):
    """A closed form when the horizon can space all centers by at least d ticks."""
    H,m,d,b,minimum=params(H,m,d,b,minimum)
    r=2*b+1
    if m<r:
        return H,tuple(j*H//(m+1) for j in range(m+2))
    d=max(d,minimum)
    if H<(m+1)*d:
        raise ValueError('Use the finite solver for this timing grid')
    q,l=divmod(m,r)
    optimum=(H+(r-1-l)*d+q)//(q+1)
    base,extra=divmod(H-(m+1)*d,q+1)
    t=[0]
    for j in range(m+1):
        t.append(t[-1]+d+(base+int(j//r<extra) if j%r==0 else 0))
    assert t[-1]==H and worst(t,d,b)['gap']==optimum
    return optimum,tuple(t)


def profiles(m):
    """Enumerate all monotone maps f(j)>j, including the terminal sentinel."""
    def next_row(i,lower,row):
        if i>m:
            yield row
            return
        for v in range(max(i+1,lower),m+2):
            yield from next_row(i+1,v,row+(v,))
    yield from next_row(1,2,())


def constraints(H,f,d,b,minimum):
    """Edge (i,j,w) denotes t[j] <= t[i] + w. Gap constraints have a separate cap."""
    m=len(f)
    fixed=[(0,m+1,H),(m+1,0,-H)]
    fixed.extend((j+1,j,-minimum) for j in range(m+1))
    for i,k in enumerate(f,1):
        if k<=m:
            fixed.append((k,i,-d))
        if k>i+1:
            fixed.append((i,k-1,d-1))
    return fixed,tuple(enumerate(touched(f,b)))


def solution(n,fixed,bounds,cap):
    """Integer difference constraints. None means that a negative cycle exists."""
    values=[0]*n
    edges=fixed+[(a,b,cap) for a,b in bounds]
    for _ in range(n):
        progress=False
        for i,j,w in edges:
            if values[j]>values[i]+w:
                values[j]=values[i]+w
                progress=True
        if not progress:
            return tuple(z-values[0] for z in values)
    return None


def exact(H,m,d,b=1,minimum=1):
    """Minimize the longest common gap, including when the closed form does not apply.

    Enumerating Catalan(m) maps is intended for modest budgets.
    """
    H,m,d,b,minimum=params(H,m,d,b,minimum)
    initial=tuple(i*H//(m+1) for i in range(m+2))
    incumbent=worst(initial,d,b)['gap'],initial
    for f in profiles(m):
        links,targets=constraints(H,f,d,b,minimum)
        def solve(cap):
            return solution(m+2,links,targets,cap)
        hi=incumbent[0]-1
        trial=solve(hi)
        if trial is None:
            continue
        lo=0
        while hi>lo+1:
            mid=(lo+hi)//2
            data=solve(mid)
            if data is not None:
                trial=data
                hi=mid
            else:
                lo=mid
        assert trial[-1]==H and successors(trial,d)==f
        assert worst(trial,d,b)['gap']==hi
        incumbent=hi,trial
    return incumbent


def limits(tick,rate,alpha):
    if not all(isfinite(x) for x in (tick,rate,alpha)) or tick<=0 or rate<0 or not 0<=alpha<pi/4:
        raise ValueError('Invalid time scale, rate or angular bound')


def margin(xs,d,b,tick,rate,alpha):
    limits(tick,rate,alpha)
    return pi/2-(worst(xs,d,b)['gap']*tick*rate+2*alpha)


def counterexample(xs,d,b,tick,rate,alpha):
    """Pair of continuous lifts with different endpoint parity and the same readout."""
    t=stamps(xs)
    limits(tick,rate,alpha)
    w=worst(t,d,b)
    if rate*tick*w['gap']<pi/2-2*alpha:
        raise ValueError('Grid has a strictly positive margin')
    a,c=w['left'],w['right']
    left=w['windows'][::2]
    right=w['windows'][1::2]
    y=[]
    forward=[]
    for x in t:
        z=alpha+(pi/2-2*alpha)*min(1.,max(0.,(x-a)/(c-a)))
        forward.append(z)
        if x<=a:
            y.append(0.)
        elif x>=c:
            y.append(pi/2)
        elif any(u<=x<u+d for u in left):
            y.append(-z)
        else:
            assert any(u<=x<u+d for u in right)
            y.append(z)
    return dict(ticks=t,gap=w,first=forward,second=[-z for z in forward],
                left_windows=left,right_windows=right,axis=y)


def masks(xs,d,b=1):
    """Inclusion-maximal admissible sets of corrupted indices, endpoints excluded."""
    t=stamps(xs)
    d,b=integer(d,1),integer(b,0)
    interior=range(1,len(t)-1)
    windows=[frozenset(j for j in interior if x<=t[j]<x+d) for x in t[1:-1]]
    active={frozenset()}
    for _ in range(min(b,len(windows))):
        expanded={v|w for v in active for w in windows}
        large=[]
        for x in sorted(expanded,key=lambda y:-len(y)):
            if not any(x<=s for s in large):
                large.append(x)
        active=set(large)
    return tuple(sorted(tuple(sorted(x)) for x in active))


def merge(parts):
    out=[]
    for left,right in sorted(parts):
        if not out or out[-1][1]<left:
            out.append([left,right])
        elif out[-1][1]<right:
            out[-1][1]=right
    return out


def reachable(xs,axis,omit,tick,rate,alpha):
    """Compute every feasible lift at the endpoint for one fault hypothesis."""
    reach=[(axis[0]-alpha,axis[0]+alpha)]
    prev=0
    for j in range(1,len(xs)):
        if j in omit:
            continue
        budget=rate*tick*(xs[j]-xs[prev])
        new=[]
        for lo,hi in reach:
            low,high=lo-budget-EPS,hi+budget+EPS
            start=ceil((low-axis[j]-alpha)/pi-EPS)
            end=floor((high-axis[j]+alpha)/pi+EPS)
            for k in range(start,end+1):
                a=max(low,axis[j]+k*pi-alpha)
                c=min(high,axis[j]+k*pi+alpha)
                if a<=c:
                    new.append((a,c,k))
        if not new:
            return ()
        if j==len(xs)-1:
            return tuple(sorted(set(z[2] for z in new)))
        reach=merge((a,c) for a,c,_ in new)
        prev=j
    raise AssertionError('No trusted endpoint')


def recover(xs,axis,d,b,tick,rate,alpha):
    """Admissible exit assignments under a fixed, declared motion and measurement model."""
    t=stamps(xs)
    limits(tick,rate,alpha)
    y=tuple(float(v) for v in axis)
    if len(y)!=len(t) or not all(isfinite(z) and abs(z)<=pi+EPS for z in y):
        raise ValueError('Provide one finite axis representative in [-pi,pi] for each time')
    candidates=set()
    explanations=[]
    for bad in masks(t,d,b):
        lifts=reachable(t,y,bad,tick,rate,alpha)
        if lifts:
            explanations.append((bad,lifts))
            candidates.update(k%2 for k in lifts)
    return dict(candidates=tuple(sorted(candidates)),
                status=['inconsistent','unique','ambiguous'][len(candidates)],
                explanations=explanations)


def from_centers(xs,positions,d,b,tick,rate,alpha):
    """Input ordered positions determine the output convention; order inside the gap is irrelevant."""
    y=[]
    for (x0,y0),(x1,y1) in positions:
        if not all(isfinite(v) for v in [x0,y0,x1,y1]) or not hypot(x1-x0,y1-y0)>0:
            raise ValueError('Degenerate or missing axis')
        y.append(atan2(y1-y0,x1-x0))
    return recover(xs,y,d,b,tick,rate,alpha)


PLANS={'center3': [-200, -150, -100, -50, 0, 175, 200, 225, 400], 'tight6': [-50, 0, 127, 132, 137, 264, 269, 274, 400], 'even6': [-50, 0, 57, 114, 171, 229, 286, 343, 400], 'spread6': [-50, 0, 100, 125, 150, 250, 275, 300, 400], 'spread7': [0, 92, 117, 142, 234, 259, 284, 375, 400]}
MODEL={'coefficient': [0.006794190507547832, 0.1998032871734057, -0.2556217801865015, 0.06276792673207833, -0.06287450537519963, -0.00913558009823217, 0.11566895948143688, 0.14659722010855827, -0.04940139146006891, 0.06472517301999198, -0.00012284489211026675, 0.02248656545747122, 0.06432041013577533, -0.007339540103167737, 0.0427782684152055, 0.03217616149905539, 0.23250723553253022, 0.9995203872855302, -0.764803173186208, 0.4397556204356799, 0.15874829961505407, -0.07551546363628052, 0.6214137637277662, 0.6907036123806212, 0.022122233265597886, -0.013796972706713996, 0.0181436885145123, -0.030056454045638375, 0.09977545899742384, 0.004436583320297367, -0.04500983685435121, -0.009243318477311508, -0.03929721893094791, -0.021555572533289456, 0.08732214061342003, -0.093145860829694, 0.13436486932895592, 0.00645723401210604, -0.04614293084640225, -0.010240848603444002, -0.0056561348111895835, -0.03784428179732144, 0.03162215145355697, -0.07054889418985985, 0.07550906705805423, -0.012720561247598246, 6.194752522056075e-06, 0.028616192101538502, -0.07218725537221723, -0.0061582693492115235, 0.0948088925740023, -0.1012471228525187, 0.09338009006815462, -0.00869676494267263, 0.03318780727446631, -0.02781040263091851, -0.0798252254432004, -0.08015691619436456, 0.19651326694279936, -0.20063414405440758, 0.22496932281565163, 0.003582939724224045, -0.03218793180318218, -0.062209533258947576, 0.11764312364678754, 0.045872264629886556, -0.21638739786069772, 0.19932071898058487, -0.0043719473539328, -0.018022171887702016, -0.05311211979389384, 0.036505540326173584]}


def measure(counts,index,pixels,hom):
    """Read sparse *integrated* pixels. All operations are local to one exposure.

    Rows are independent nine-time packets. Camera order is fixed. No opposite
    trajectory, latent motion, class, pre-integration views or grouping flags.
    """
    if counts.ndim!=3 or counts.shape[1:]!=(9,2) or hom.shape!=(len(counts),2,3,3):
        raise ValueError('Expected N packets with two planar camera maps')
    b = counts.size
    row = np.repeat(np.arange(b),counts.ravel())
    if not len(row) or len(pixels)!=len(row) or len(index)!=len(row):
        raise ValueError('Missing or invalid frame buffer')
    camera = (row//18)*2+row%2
    h = np.linalg.inv(hom.reshape(-1,3,3))
    u,v = index%W,index//W
    def linear(i):
        return h[camera,i,0]*u+h[camera,i,1]*v+h[camera,i,2]
    z = linear(2)
    x,y = linear(0)/z,linear(1)/z
    area = abs(np.linalg.det(h))[camera]/abs(z)**3
    levels = pixels.astype(float)
    # Discard dark readout tails. The world-plane area corrects perspective.
    intensity = np.maximum(0.,levels-7.)
    w = intensity*area
    def total(value):
        return np.bincount(row,value,minlength=b)
    mass = total(w).clip(min=1.e-14)
    cx,cy = total(x*w)/mass,total(y*w)/mass
    a,c = x-cx[row],y-cy[row]
    # Split the unmarked pair along its largest principal axis.
    theta = .5*np.arctan2(total(2*w*a*c),total(w*(a*a-c*c)))
    side = a*np.cos(theta)[row]+c*np.sin(theta)[row]>0
    def centers(weight,slot):
        table = 2*row+slot
        def accum(q):
            return np.bincount(table,q,minlength=2*b)
        m = accum(weight)
        coords = np.stack([accum(x*weight),accum(y*weight)],-1)/m[:,None].clip(min=1.e-14)
        return coords.reshape(b,2,2),m.reshape(b,2)
    for _ in range(2):
        p,_ = centers(w,side)
        mid = p.mean(1)
        base = p[:,1]-p[:,0]
        side = ((x-mid[row,0])*base[row,0]+(y-mid[row,1])*base[row,1])>0
    pair,mass = centers(w,side)
    # Mark an unobserved or degenerate pair explicitly.
    ok = (mass.min(1)>1.e-6)&(np.linalg.norm(pair[:,0]-pair[:,1],axis=1)>.08)
    by_camera = pair.reshape(-1,2,2,2)
    axes = by_camera[:,:,1]-by_camera[:,:,0]
    flip = (axes[:,0]*axes[:,1]).sum(1)<0
    by_camera[flip,1] = by_camera[flip,1,::-1].copy()
    midpoint = by_camera.mean(1)
    swap = midpoint[:,0,0]>midpoint[:,1,0]
    midpoint[swap] = midpoint[swap,::-1].copy()
    midpoint[~ok.reshape(-1,2).all(1)] = np.nan
    # Estimate brightness from an intensity-weighted average; no oracle gain.
    mean = total(w*intensity)/total(w).clip(min=1.e-14)
    level = intensity/mean[row].clip(min=1.)
    variants = (level,np.sqrt(level),level**2,np.maximum(0.,level-.15),
                np.minimum(level,.8),(level>.55).astype(float),
                np.clip((level-.15)/.60,0.,1.),np.clip((level-.45)/.55,0.,1.))
    differences = []
    for alt in variants:
        p,_ = centers(alt*area,side)
        vector = (p[:,1]-p[:,0]).reshape(-1,2,2)
        l,r = vector[:,0],vector[:,1]
        # Principal difference of two unoriented axis angles modulo pi.
        d = np.arctan2(l[:,0]*r[:,1]-l[:,1]*r[:,0],(l*r).sum(1))
        differences.append((-d+np.pi/2)%np.pi-np.pi/2)
    diff = np.stack(differences,-1)
    mean = mean.reshape(-1,2)
    info = np.stack([np.linalg.norm(midpoint[:,0]-midpoint[:,1],axis=1),
                     mean.mean(1),abs(mean[:,0]-mean[:,1]),
                     np.std(diff,axis=1),counts.reshape(-1,2).mean(1)],axis=1)
    return dict(center=midpoint.reshape(-1,9,2,2),diff=diff.reshape(-1,9,len(MOMENTS)),
                info=info.reshape(-1,9,5))


def basis(obs):
    """Bounded odd components. A polarity change multiplies every column by -1."""
    width = obs['width']
    pre = (obs['diff']/(MEAN_LAG*width[:,:,None])).clip(-6.,6.)
    q = np.concatenate([width[:,:,None],obs['info']],axis=2)
    q = (q-[.032,.22,150.,25.,.02,110.])/[.012,.08,35.,30.,.015,35.]
    q = np.nan_to_num(q).clip(-3,3)
    odd = np.concatenate([pre,np.tanh(pre),np.tanh(.25*pre),
                          (q[:,:,:,None]*pre[:,:,None,:]).reshape(*width.shape,-1)],axis=2)
    return obs['polarity'][:,:,None]*odd


def readings(obs,meter):
    x = basis(obs)
    raw = x[:,:,:len(MOMENTS)].clip(-2.,2.)
    learned = (x@np.asarray(meter['coefficient'])).clip(-2.,2.)
    return np.concatenate([raw,learned[:,:,None]],axis=2)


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


def inspect_frames(gray,hom,width,polarity,ticks,sensor,reported_flip=None):
    """Evaluate one nine-pair packet. No true labels, group identifiers or fault data."""
    x=np.asarray(gray)
    h=np.asarray(hom,dtype=float)
    ua=np.asarray(width,dtype=float)
    commands=np.asarray(polarity)
    t=np.asarray(ticks)
    if x.shape!=(9,2,120,160) or x.dtype!=np.uint8:
        raise ValueError('Expected nine pairs of 120 by 160 uint8 images')
    if h.shape!=(2,3,3) or not np.isfinite(h).all() or (abs(np.linalg.det(h))<1.e-10).any():
        raise ValueError('Two nonsingular V003 maps required')
    if ua.shape!=(9,) or not ((ua>=.020)&(ua<=.022)).all():
        raise ValueError('Exposure times must be 20 through 22 milliseconds in seconds')
    if commands.shape!=(9,) or not np.isin(commands,[-1,1]).all():
        raise ValueError('Provide nine signs in chronological order')
    if t.shape!=(9,) or t.dtype.kind not in 'iu':
        raise ValueError('Use integer 5 ms ticks')
    active=[k for k,y in PLANS.items() if list(t)==y]
    if len(active)!=1:
        raise ValueError('Unknown schedule')
    if np.asarray(sensor).shape==() and np.asarray(sensor).dtype.kind in 'ui' and int(sensor) in (0,1):
        sensor='U' if int(sensor)==0 else 'W'
    if np.asarray(sensor).shape!=() or str(sensor) not in ('U','W'):
        raise ValueError('Expected U (uniform) or W (opposite signed ramps)')
    if reported_flip is not None and (not isinstance(reported_flip,Integral)
                                      or isinstance(reported_flip,bool) or reported_flip not in (0,1)):
        raise ValueError('A response bit 0 or 1 is required')
    name=active[0]
    flat=x.reshape(18,-1)
    row,col=np.nonzero(flat)
    count=np.bincount(row,minlength=18)
    if (count==0).any():
        raise ValueError('Empty view. This experiment handles spurious pairs, not missing images')
    obs=measure(count.reshape(1,9,2),col,flat[row,col],h[None])
    obs.update(width=ua[None],polarity=commands[None])
    speed=readings(obs,MODEL)
    out=decode(obs['center'],speed,name,str(sensor)=='W')
    origin=PLANS[name].index(0)
    actual=PLANS[name][origin:]
    main=recover(actual,out['axis'][0,origin:],D,1,TIME,OMEGA,ALPHA)
    identity=main['candidates']
    if sum(1<<j for j in identity)!=out['feasible'][0]:
        raise ArithmeticError('Interval check disagreement')
    slot=int(out['query'][0])
    value=dict(plan=name,query_index=slot,query_seconds=int(t[slot])*TIME,status=main['status'],
               candidates=list(identity),conditionally_unique=len(identity)==1,
               margin_radians=margin(actual,D,1,TIME,OMEGA,ALPHA),
               assumed_axis_bound_radians=ALPHA,assumed_burst_ms=100)
    if reported_flip is not None:
        value['reported_flip']=int(reported_flip)
        value['forced_diagnostic']=int(out['answer'][0,COST.index('interval_dp'),reported_flip])
        value['forced_agrees_with_set']=value['forced_diagnostic'] in identity
    return value


def main():
    if not __debug__:
        raise RuntimeError('Keep assertions on')
    parser=argparse.ArgumentParser(description='Inspect one OccLoop simulated packet')
    parser.add_argument('input')
    parser.add_argument('--reported-flip',type=int,choices=[0,1])
    args=parser.parse_args()
    with np.load(args.input,allow_pickle=False) as f:
        result=inspect_frames(**dict(f),reported_flip=args.reported_flip)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
