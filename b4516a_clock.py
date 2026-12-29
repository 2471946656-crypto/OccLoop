"""B45.16a. Recover endpoint parity with unknown, nonuniform trigger jitter.

Integer times are in microseconds, with possible half-microsecond endpoints
represented by doubled integers inside the interval-cover routines. Angle
rates are radians per second. Every pair of cameras shares one common clock.
"""
from math import ceil,floor,isfinite,pi
from numbers import Integral
from b4516_schedule import integer,formula,exact,limits

MICRO=1000000
EPS=1.e-11


def vector(value,n):
    if isinstance(value,Integral):
        value=[value]*n
    result=tuple(integer(x,0) for x in value)
    if len(result)!=n:
        raise ValueError('Expected one value per pair')
    return result


class Rig:
    """Time windows must be strictly ordered even at maximum jitter.

    A corrupted observation need not be visibly missing. Every interior image
    can be corrupted if a burst meets its exposure, including boundary contact.
    The two anchors are independently protected. A burst need not alter every
    image it reaches.
    """
    def __init__(self,centers_us,jitter_us,width_us,burst_us,b=1):
        self.ts=t=tuple(integer(x,0) for x in centers_us)
        self.n=n=len(t)
        if n<2 or t[0]:
            raise ValueError('Need an entry at zero and a later exit')
        self.err=e=vector(jitter_us,n)
        self.w=w=vector(width_us,n)
        self.b=integer(b,0)
        self.B=B=integer(burst_us,0)
        self.lo=tuple(s-a for s,a in zip(t,e))
        self.hi=tuple(s+a for s,a in zip(t,e))
        if any(left>=right for left,right in zip(self.hi,self.lo[1:])):
            raise ValueError('Clock windows must preserve strict ordering')
        # Twice the possible starting times of a burst meeting each exposure.
        self.windows=tuple((2*(x-B)-z,2*y+z) for x,y,z in zip(self.lo,self.hi,w))

    def mask(self,q):
        """Set of internal indices a single burst might affect, given start q/2."""
        return frozenset(i for i,(a,c) in enumerate(self.windows)
                         if 0<i<self.n-1 and a<=q<=c)

    def covers(self):
        """Only inclusion-maximal sets of indices need to be discarded."""
        single={self.mask(q) for _,q in self.windows[1:-1]}
        groups={frozenset()}
        for _ in range(min(self.b,self.n-2)):
            combined={g|target for g in groups for target in single}
            largest=[]
            for v in sorted(combined,key=lambda x:-len(x)):
                if not any(v<=x for x in largest):
                    largest.append(v)
            groups=set(largest)
        return tuple(sorted(tuple(sorted(x)) for x in groups))

    def stab(self,i,j):
        points=[]
        for a,c in sorted(self.windows[i+1:j],key=lambda z:z[1]):
            if not points or a>points[-1]:
                points.append(c)
        return tuple(points)

    def worst(self):
        """Worst gap in actual microseconds, including the two endpoint errors."""
        candidates=[]
        for i in range(self.n-1):
            for j in range(i+1,self.n):
                starts=self.stab(i,j)
                if len(starts)<=2*self.b:
                    candidates.append((self.hi[j]-self.lo[i],i,j,starts))
        width,i,j,r=max(candidates)
        return dict(gap_us=width,left=i,right=j,starts2=r)

    def margin(self,rate,alpha):
        limits(1.,rate,alpha)
        return pi/2-2*alpha-rate*self.worst()['gap_us']/MICRO

    def witness(self,rate,alpha):
        """Two opposite endpoint assignments, one observation and one actual clock."""
        if self.margin(rate,alpha)>0:
            raise ValueError('A strictly positive margin rules out this construction')
        bound=self.worst()
        i,j=bound['left'],bound['right']
        starts=bound['starts2']
        clock2=[2*x for x in self.ts]
        clock2[i],clock2[j]=2*self.lo[i],2*self.hi[j]
        damaged=[[],[]]
        for k in range(i+1,j):
            v=next(z for z,q in enumerate(starts) if k in self.mask(q))
            q=starts[v]
            clock2[k]=max(2*self.lo[k],q-self.w[k])
            assert clock2[k]<=min(2*self.hi[k],q+2*self.B+self.w[k])
            damaged[v%2].append(k)
        length=clock2[j]-clock2[i]
        pos=[alpha+(pi/2-2*alpha)*max(0.,min(1.,(v-clock2[i])/length))
             for v in clock2]
        neg=[-x for x in pos]
        observation=[0. if k<=i else pi/2 if k>=j else neg[k] if k in damaged[0] else pos[k]
                     for k in range(self.n)]
        return dict(actual2=clock2,missing=damaged,starts2=[starts[::2],starts[1::2]],
                    first=pos,second=neg,axis=observation)

    def solve(self,y,rate,alpha):
        """Exact feasibility in real arithmetic. No nominal-label or true-clock access."""
        limits(1.,rate,alpha)
        y=tuple(float(x) for x in y)
        if len(y)!=self.n or not all(isfinite(x) and abs(x)<=pi+EPS for x in y):
            raise ValueError('Supply one angle representative per measurement')
        out=set()
        details=[]
        for removed in self.covers():
            lifts=self._propagate(y,removed,rate,alpha)
            if lifts:
                details.append((removed,lifts))
                out.update(k%2 for k in lifts)
        return dict(status=['inconsistent','unique','ambiguous'][len(out)],
                    candidates=tuple(sorted(out)),explanations=details)

    def _propagate(self,y,removed,rate,alpha):
        # Store earliest feasible time and possible angle interval at that instant.
        prev=[(self.lo[0]/MICRO,y[0]-alpha,y[0]+alpha)]
        for i in range(1,self.n):
            if i in removed:
                continue
            left=self.lo[i]/MICRO
            right=self.hi[i]/MICRO
            nxt=[]
            for s,lo,hi in prev:
                low=lo-rate*(right-s)-EPS
                high=hi+rate*(right-s)+EPS
                a=ceil((low-y[i]-alpha)/pi-EPS)
                c=floor((high-y[i]+alpha)/pi+EPS)
                for k in range(a,c+1):
                    x=y[i]+k*pi
                    bottom,top=x-alpha,x+alpha
                    extra=max(0.,bottom-hi,lo-top)
                    if extra>rate*(right-s)+EPS:
                        continue
                    start=max(left,s+max(0.,extra-EPS)/rate) if rate else left
                    start=min(start,right)
                    slack=rate*(start-s)+2*EPS
                    A=max(bottom,lo-slack)
                    C=min(top,hi+slack)
                    if A>C:
                        raise ArithmeticError('Floating point inconsistency')
                    nxt.append((start,A,C,k))
            if not nxt:
                return ()
            if i==self.n-1:
                return tuple(sorted({k for _,_,_,k in nxt}))
            prev=[(s,a,c) for s,a,c,_ in nxt]
        raise ValueError('No trusted exit')


def robust_grid(H,m,tick_us,jitter_us,width_us,burst_us,b=1,min_us=0):
    """Exact uniform-jitter optimum. min_us is the minimum ACTUAL center spacing."""
    tick_us=integer(tick_us,1)
    e=integer(jitter_us,0)
    d=1+(integer(width_us,0)+integer(burst_us,0)+2*e)//tick_us
    amin=(max(1,integer(min_us,0))+2*e+tick_us-1)//tick_us
    if H>=(m+1)*max(amin,d) or m<2*b+1:
        gap,grid=formula(H,m,d,b,amin)
        method='formula'
    else:
        gap,grid=exact(H,m,d,b,amin)
        method='finite'
    clock=Rig([x*tick_us for x in grid],e,width_us,burst_us,b)
    answer=clock.worst()
    assert answer['gap_us']==gap*tick_us+2*e
    return dict(algorithm=method,spacing=amin,d=d,grid=grid,nominal_gap=gap,**answer)
