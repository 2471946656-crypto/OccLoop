"""OccLoop B45.16. Robust sampling over time-localized faults and uncertain orientation.

All scheduling variables are integer ticks. The two endpoint readings are always
reliable. A corrupted run can have a span of at most d-1 ticks. The decoder
operates on angles in radians, with period pi, and never needs simulated labels.
"""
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
