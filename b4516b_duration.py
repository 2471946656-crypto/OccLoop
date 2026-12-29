"""B45.16b. How long would a single hidden fault have to be for either identity?

No simulated positions or hidden trigger times are inputs. Time intervals are
closed. Durations are returned in *half* microseconds (integer). Zero includes
a single contact of zero duration as well as the no-fault explanation.
"""
from math import pi,isfinite
from numbers import Integral
from b4516a_clock import Rig,integer,limits,MICRO


def covers(clock):
    """Enumerate maximal sets for critical start/end pairs, not every subset."""
    if clock.b!=1:
        raise ValueError('Exactly one optional fault interval is modeled')
    windows=clock.windows[1:-1]
    if not windows:
        return ((0,(),0),)
    blocks={}
    # At B=0, windows are the union of all possible exposure instants.
    if clock.B:
        raise ValueError('Create the duration model at zero length')
    for _,s in windows:
        for lo,_ in windows:
            t=max(s,lo)
            mask=tuple(j for j,(a,c) in enumerate(windows,1) if s<=c and a<=t)
            item=(t-s,s)
            if mask not in blocks or item<blocks[mask]:
                blocks[mask]=item
    return tuple(sorted((d,m,s) for m,(d,s) in blocks.items()))


def duration2(clock,omit):
    if not omit:
        return 0
    if clock.B or any(i<1 or i>=clock.n-1 for i in omit):
        raise ValueError('Only interior measurements')
    return max(0,max(clock.windows[i][0] for i in omit)-min(clock.windows[i][1] for i in omit))


def on_records(need2,maximum_us):
    """Mask 0 is inconsistent, 1 keeps order, 2 swaps it, 3 remains undecided."""
    cap=2*integer(maximum_us,0)
    if len(need2)!=2 or any(not isinstance(x,Integral) or x<0 for x in need2 if x is not None):
        raise ValueError('Two duration bounds required')
    return sum(1<<i for i,d in enumerate(need2) if d is not None and d<=cap)


class Duration:
    """One optimizer for a specified shutter schedule and known timing uncertainty."""
    def __init__(self,centers_us,jitter_us,width_us,rate,alpha):
        limits(1.,rate,alpha)
        self.clock=clock=Rig(centers_us,jitter_us,width_us,0,b=1)
        self.blocks=covers(clock)
        self.rate=rate
        self.alpha=alpha
        for d,removed,s in self.blocks:
            assert duration2(clock,removed)==d

    def infer(self,axis):
        y=tuple(float(z) for z in axis)
        if len(y)!=self.clock.n or any(not isfinite(z) or abs(z)>pi+1.e-11 for z in y):
            raise ValueError('One finite axis in [-pi,pi] for each exposure')
        need=[None,None]
        proof=[None,None]
        for duration,discard,start in self.blocks:
            for k in self.clock._propagate(y,discard,self.rate,self.alpha):
                bit=k%2
                if need[bit] is None:
                    need[bit]=duration
                    proof[bit]=dict(removed=discard,start2=start,finish2=start+duration,lift=k)
            if None not in need:
                break
        return dict(required2=tuple(need),witnesses=tuple(proof))

    def worst(self):
        """Smallest B admitting a pair of indistinguishable records in the axis model.

        This is a global fragility threshold for fixed schedules. None means no
        interval can create two opposite assignments even after removing all interiors.
        """
        c=self.clock
        best=None
        for i in range(c.n-1):
            for j in range(i+1,c.n):
                gap=c.hi[j]-c.lo[i]
                if self.rate*(gap/MICRO)+2*self.alpha<pi/2:
                    continue
                inside=set(range(i+1,j))
                for x,u,a in self.blocks:
                    remaining=inside.difference(u)
                    v=tuple(sorted(remaining))
                    y=duration2(c,v)
                    item=(max(x,y),i,j,u,v)
                    if best is None or item<best:
                        best=item
        if best is None:
            return None
        need2,i,j,u,v=best
        return dict(required2=need2,from_index=i,to_index=j,remove_first=u,remove_second=v)
