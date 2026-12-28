"""Minimum fixed exposures and optional clock messages for a bounded common delay.

Interior measurements refer to the requested time minus an unknown constant.
The two boundary times are accurate. Only NumPy and the local clearance files are needed.
"""
from itertools import combinations
from math import inf,ceil,log2
import numpy as np

from b456_clearance import inputs,schedule,decode,integer


def _validate(lag):
    low,high = map(float,lag)
    if not np.isfinite([low,high]).all() or not 0<=low<=high:
        raise ValueError("common lag must be a closed finite nonnegative interval")
    return low,high


def envelope(times,lag):
    """Each proper interval has exactly its worst possible duration on this virtual grid."""
    low,high = _validate(lag)
    z = np.array(times,float,copy=True)
    if len(z)>2:
        if z[1]-z[0]<=high:
            raise ValueError("an admissible lag can move an interior observation past the entrance")
        z[1:-1] -= low
        z[-1] += high-low
    return z


def plan(times,n,speed,spacing,error=0.,bad=0,lost=0,lag=(0.,0.)):
    lo,hi = _validate(lag)
    t,bound,r = inputs(times,n,speed,spacing,error,bad,lost,'bounded')
    if speed*(t[-1]-t[0])<bound:
        ids = [0,len(t)-1]
    else:
        use = np.flatnonzero((t-t[0]>hi)&(t<t[-1]))
        use = np.r_[0,use,len(t)-1]
        virtual = envelope(t[use],(lo,hi))
        solution = schedule(virtual,n,speed,spacing,error,bad,lost,'bounded')
        if solution['status']!='conditional':
            return dict(status='insufficient_grid',interiors=None,lag=[lo,hi])
        ids = use[solution['indices']].tolist()
    selected = t[ids]
    virtual = envelope(selected,(lo,hi))
    stride = min(len(virtual)-1,r)
    gap = float((virtual[stride:]-virtual[:-stride]).max())
    assert speed*gap<bound
    return dict(status='conditional',lag=[lo,hi],indices=ids,times=selected.tolist(),
                interiors=len(ids)-2,max_gap=gap)


def observe(positions,times,speed,spacing,error=0.,bad=0,lost=0,lag=(0.,0.),erased=()):
    x = np.asarray(positions,float)
    if x.ndim!=3 or len(x)!=len(times):
        raise ValueError("need one position set per selected time")
    t,bound,_ = inputs(times,x.shape[1],speed,spacing,error,bad,lost,'bounded')
    low,high = _validate(lag)
    if speed*(t[-1]-t[0])<bound:
        return decode(x,t,speed,spacing,error,bad,lost,erased,'bounded')
    return decode(x,envelope(t,(low,high)),speed,spacing,error,bad,lost,erased,'bounded')


def messages(times,n,speed,spacing,budget,lag,estimate_error=0.,error=0.,bad=0,lost=0):
    """Enumerate candidate schedules, cover a continuous clock interval by open intervals.

    Intended for small grids. The messages identify choices of a precomputed schedule
    from a bounded-precision clock estimate. They convey no trajectory information.
    """
    low,high = _validate(lag)
    t,bound,r = inputs(times,n,speed,spacing,error,bad,lost,'bounded')
    count = min(integer(budget),len(t)-2)
    if not np.isfinite(estimate_error) or estimate_error<0:
        raise ValueError("need nonnegative finite clock error")
    failure = dict(status='insufficient_information',messages=None,bits=None)
    if bound<=0:
        return failure
    if speed*(t[-1]-t[0])<bound:
        return dict(status='conditional',messages=1,bits=0,schedules=[[0,len(t)-1]],cuts=[])
    if count<r:
        return failure
    tau = bound/speed
    possible = []
    for size in range(r,count+1):
        for inner in combinations(range(1,len(t)-1),size):
            u = t[list(inner)]
            stride = min(size-1,r)
            if stride and (u[stride:]-u[:-stride]).max()>=tau:
                continue
            left = u[r-1]-t[0]-tau
            right = min(u[0]-t[0],u[-r]-t[-1]+tau)
            if not (left<right and left<high and right>low):
                continue
            # [low,high] intersect [estimate-e,estimate+e] must fit strictly inside.
            a = -inf if left<low else left+estimate_error
            b = inf if right>high else right-estimate_error
            if a<b:
                possible.append((a,b,[0,*inner,len(t)-1]))
    selected = []
    frontier = low-estimate_error
    while frontier<=high+estimate_error:
        legal = [z for z in possible if z[0]<frontier<z[1]]
        if not legal:
            return failure
        best = max(legal,key=lambda y:y[1])
        selected.append(best)
        frontier = best[1]
    cuts = [float((cur[1]+nxt[0])/2) for cur,nxt in zip(selected,selected[1:])]
    return dict(status='conditional',messages=len(selected),bits=ceil(log2(len(selected))),
                schedules=[z[2] for z in selected],cuts=cuts)


if __name__=='__main__':
    import argparse
    import json
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('plan','observe','messages'))
    p.add_argument('input',type=Path)
    cfg = p.parse_args()
    data = json.loads(cfg.input.read_text(encoding='utf8'))
    answer = dict(plan=plan,observe=observe,messages=messages)[cfg.mode](**data)
    print(json.dumps(answer,indent=2,allow_nan=False))
