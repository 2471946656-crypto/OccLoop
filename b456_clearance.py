"""Uniform pre-capture clearance bound and a NumPy-only interleaved identity decoder.

The theorem assumes Euclidean centers, constant cardinality, trusted boundary frames,
continuous separation and a valid speed limit. It cannot establish those premises.
"""
from collections import Counter
from math import pi, sin, cos
import operator
import numpy as np

from b455_fault import cover

# Narrow conservative guard at floating-point equality. No widening of the safe region.
GUARD = 64*np.finfo(float).eps


def integer(value, lower=0):
    if isinstance(value,(bool,np.bool_)) or operator.index(value)<lower:
        raise ValueError(f'expected an integer of at least {lower}')
    return int(value)


def coefficient(n, rule='sharp'):
    n = integer(n,2)
    if rule=='sharp':
        return pi/(2*n*sin(pi/n))
    if rule=='endpoint':
        return .5/cos(pi/(2*n))
    if rule=='half':
        return .5
    raise ValueError('unknown clearance rule')


def inputs(times, n, speed, spacing, error, bad, lost, rule='sharp'):
    t = np.asarray(times,float)
    if t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or not (np.diff(t)>0).all():
        raise ValueError('finite increasing timestamps including two boundaries required')
    if (not np.isfinite([speed,spacing,error]).all() or speed<0 or error<0
            or spacing<=0 or not np.isfinite(t[-1]-t[0])):
        raise ValueError('require finite speed >= 0, error >= 0 and positive spacing')
    if rule=='bounded':
        from b458_bound import limit
        margin = max(0.,limit(n,spacing,error)-GUARD*spacing)
    else:
        if spacing<=2*error:
            raise ValueError('require spacing > 2 error')
        margin = coefficient(n,rule)*(spacing-2*error)*(1-GUARD)-2*error
    demand = 1+2*integer(bad)+integer(lost)
    return t,margin,demand


def schedule(times, n, speed, spacing, error=0., bad=0, lost=0, rule='sharp'):
    """Only a time grid and physical limits, no trajectory, appearances or identities."""
    t,margin,r = inputs(times,n,speed,spacing,error,bad,lost,rule)
    last = [-1]
    i = 0
    for j in range(1,len(t)):
        while i<j and speed*(t[j]-t[i]) >= margin:
            i += 1
        last.append(i-1)
    selected,fail = cover(last,r)
    out = dict(rule=rule, demand=r, max_displacement_exclusive=float(margin))
    if selected is None:
        return dict(out,status='insufficient_grid',interval=list(fail),interiors=None)
    ids = [0,*selected,len(t)-1]
    return dict(out,status='conditional',interiors=len(selected),indices=ids,times=t[ids].tolist())


def hungarian(cost):
    """Dense square linear assignment. Row to column permutation via augmenting paths."""
    a = np.asarray(cost,float)
    if a.ndim!=2 or not len(a) or len(a)!=a.shape[1] or not np.isfinite(a).all():
        raise ValueError('finite square cost matrix required')
    n = len(a)
    rows = np.zeros(n+1,int)
    u = np.zeros(n+1)
    v = np.zeros(n+1)
    back = np.zeros(n+1,int)
    for root in range(1,n+1):
        rows[0] = root
        used = np.zeros(n+1,bool)
        minima = np.full(n+1,np.inf)
        j = 0
        while rows[j]:
            used[j] = True
            i = rows[j]
            unused = np.flatnonzero(~used)
            distance = a[i-1,unused-1]-u[i]-v[unused]
            better = distance<minima[unused]
            changed = unused[better]
            minima[changed] = distance[better]
            back[changed] = j
            j = unused[minima[unused].argmin()]
            step = minima[j]
            u[rows[used]] += step
            v[used] -= step
            minima[unused] -= step
        while j:
            previous = back[j]
            rows[j] = rows[previous]
            j = previous
    return rows[1:].argsort()


def match(x,y):
    """Minimum sum of squared distances. No square root inside the objective."""
    x,y = np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or x.shape!=y.shape:
        raise ValueError('two equal-sized point sets required')
    with np.errstate(over='raise',invalid='raise'):
        cost = np.square(x[:,None]-y[None,:]).sum(2)
        return hungarian(cost)


def chains(length,r):
    """Interior slots start at 1. All chains share both reliable endpoints."""
    for first in range(1,r+1):
        yield [0,*range(first,length-1,r),length-1]


def decode(positions, times, speed, spacing, error=0., bad=0, lost=0, erased=(), rule='sharp'):
    """Received slots in planned order. Marked erasures may be dummy arrays.

    The budget is checked before reading positions. Do not remove erased rows.
    The majority covers whole exit assignments, not separately chosen object IDs.
    """
    x = np.asarray(positions,float)
    if x.ndim!=3 or len(times)!=len(x) or x.shape[2]<1:
        raise ValueError('need [slots, points, coordinates] including erased slots')
    n = x.shape[1]
    t,margin,r = inputs(times,n,speed,spacing,error,bad,lost,rule)
    flags = set(map(integer,erased))
    if len(flags)>lost or not flags.issubset(range(1,len(x)-1)):
        raise ValueError('only interior losses up to the declared budget can be flagged')
    stride = min(r,len(t)-1)
    gap = float((t[stride:]-t[:-stride]).max())
    failure = dict(exit_to_entry=None,max_chain_gap=gap)
    if speed*gap>=margin:
        return dict(failure,status='insufficient_schedule')
    # If the two anchors alone suffice there is no reason to read suspect positions.
    direct = speed*(t[-1]-t[0])<margin
    routes = [[0,len(t)-1]] if direct else chains(len(t),r)
    lo = np.triu_indices(n,1)
    slack = 1.e-10*max(spacing,1.)
    votes = Counter()
    skipped = rejected = attempts = 0
    for ids in routes:
        if not flags.isdisjoint(ids):
            skipped += 1
            continue
        attempts += 1
        xx = x[ids]
        if (not np.isfinite(xx).all() or
                np.linalg.norm(xx[:,lo[0]]-xx[:,lo[1]],axis=2).min()+slack<spacing-2*error):
            rejected += 1
            continue
        label = np.arange(n)
        for i,j in zip(ids,ids[1:]):
            try:
                p = match(x[i],x[j])
            except FloatingPointError:
                rejected += 1
                break
            if np.linalg.norm(x[i]-x[j,p],axis=1).max()>speed*(t[j]-t[i])+2*error+slack:
                rejected += 1
                break
            label = label[p.argsort()]
        else:
            votes[tuple(map(int,label))] += 1
    choice,count = votes.most_common(1)[0] if votes else (None,0)
    details = dict(max_chain_gap=gap,attempts=attempts,skipped=skipped,rejected=rejected,
                   votes_for_winner=count,used_endpoints_only=bool(direct))
    # Any error-free chain must return the truth. More exceptions contradict the premises.
    if count*2<=attempts or attempts-count>(0 if direct else bad):
        return dict(details,status='premises_inconsistent',exit_to_entry=None)
    return dict(details,status='conditional',exit_to_entry=list(choice))


def main():
    import argparse
    import json
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('schedule','decode'))
    p.add_argument('input',type=Path)
    a = p.parse_args()
    data = json.loads(a.input.read_text(encoding='utf8'))
    solver = schedule if a.mode=='schedule' else decode
    print(json.dumps(solver(**data),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
