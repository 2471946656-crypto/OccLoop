"""Offline robust scheduling and selected-frame decoding for anonymous bounded-speed points.

Time stamps and the two endpoint observations are trusted. A bad interior observation
may replace an entire set. No identity, acceleration bound, or schedule side channel.
"""
import json
import operator

import numpy as np

from b454_budget import TOL, _timeseries, edges, permutations_of


def _budget(z):
    if isinstance(z, (bool, np.bool_)) or operator.index(z) < 0:
        raise ValueError("fault budgets must be nonnegative integers")
    return int(z)


def thresholds(batch, times, cap):
    """Largest ambiguous i for every right endpoint j, or -1. Exact dense sets only.

    A valid path across all input times is checked first. Each record needs at
    most 2(T-1) interval probes after that pass. Equal times across the batch.
    """
    x = np.asarray(batch, float)
    t = np.asarray(times, float)
    v = np.broadcast_to(np.asarray(cap, float), len(x))
    if x.ndim != 4 or not len(x) or not np.isfinite(x).all():
        raise ValueError("finite [records, observations, targets, coordinates] required")
    _timeseries(x[0], t, v[0], 0.)
    if (v < 0).any() or not np.isfinite(v).all():
        raise ValueError("invalid speed")
    size, length, n, dimensions = x.shape
    a, _, _, _ = edges(x[:, :-1].reshape(-1, n, dimensions),
                       x[:, 1:].reshape(-1, n, dimensions), np.tile(np.diff(t), size), False)
    lower = a.reshape(size, -1).max(1)
    if (lower > v + TOL).any():
        raise ValueError("infeasible dense record")
    i = np.zeros(size, int)
    j = np.ones(size, int)
    last = np.full((size, length), -1, int)
    probes = np.zeros(size, int)
    while True:
        row = np.flatnonzero(j < length)
        if not len(row):
            break
        l, r = i[row], j[row]
        _, upper, _, _ = edges(x[row, l], x[row, r], t[r] - t[l], False)
        probes[row] += 1
        bad = upper <= v[row] + TOL
        i[row] += bad
        done = row[(~bad) | (i[row] == r)]
        last[done, j[done]] = i[done] - 1
        j[done] += 1
    assert (probes <= 2*(length - 1)).all()
    assert (np.diff(last, axis=1) >= 0).all()
    return last, lower, probes


def cover(last, demand):
    """Return optimal interior indices and None, or None and a short witness interval.

    The largest conflicting left endpoint is nondecreasing. At most demand
    positions need checking when filling a deficit.
    """
    chosen = [False] * len(last)
    first, have = 1, 0
    for j, left in enumerate(last):
        if left < 0:
            continue
        if j - left - 1 < demand:
            return None, (int(left), j)
        while first <= left:
            have -= chosen[first]
            first += 1
        point = j - 1
        while have < demand:
            if not chosen[point]:
                chosen[point] = True
                have += 1
            point -= 1
        assert point >= left and have == demand
    return [k for k, marked in enumerate(chosen) if marked], None


def _chosen(schedule, length):
    ids = [operator.index(i) for i in schedule]
    if (len(ids) < 2 or ids[0] != 0 or ids[-1] != length-1
            or any(a >= b for a,b in zip(ids,ids[1:]))):
        raise ValueError("need increasing grid indices including both endpoints")
    return ids


def violation(last, schedule, demand):
    """First under-covered conflicting open interval, if any."""
    ids = _chosen(schedule, len(last))
    used = np.zeros(len(last), int)
    used[ids] = 1
    count = used.cumsum()
    for j, left in enumerate(last):
        if left >= 0 and count[j-1] - count[left] < demand:
            return int(left), j
    return None


def plan(positions, times, cap, bad=1, lost=0):
    """Offline exact-input optimum for a known loss budget and unknown replacements."""
    x, t = _timeseries(positions, times, cap, 0.)
    demand = 1 + _budget(lost) + 2*_budget(bad)
    last, lower, probes = thresholds(x[None], t, cap)
    sel, failure = cover(last[0], demand)
    output = dict(demand=demand, dense_lower=float(lower[0]),
                  interval_tests=int(probes[0])+len(t)-1)
    if sel is None:
        return dict(output, status='insufficient_grid', interval=list(failure), interiors=None)
    ids = [0, *sel, len(x)-1]
    assert violation(last[0], ids, demand) is None
    return dict(output, status='guaranteed', indices=ids, times=t[ids].tolist(), interiors=len(sel))


# A state is empty (None), a tuple giving a unique exit permutation, or multiple.
_MANY = object()


def _merge(a, b):
    if a is None or a == b:
        return b
    return _MANY


def check(positions, times, cap, bad=1, error=0.):
    """Use only received sets. Remove flagged losses, retaining original timestamps.

    Skip at most bad unflagged interiors. At error>0 the retained edges are
    necessary relaxations, so ambiguity need not mean two physical solutions.
    """
    x, t = _timeseries(positions, times, cap, error)
    budget = min(_budget(bad), len(x)-2)
    n = x.shape[1]
    states = [[tuple(range(n))]*(budget+1)]
    for j in range(1, len(t)):
        skips = np.arange(min(j, budget+1))
        past = j - 1 - skips
        dt = t[j] - t[past]
        low, high, best, _ = edges(x[past], np.broadcast_to(x[j], x[past].shape), dt, False)
        limit = cap + TOL + 2*error/dt
        current = [None] * (budget+1)
        for s in skips:
            if low[s] > limit[s]:
                continue
            inv = best[s].argsort()
            for k in range(s, budget+1):
                prev = states[past[s]][k-s]
                if prev is None or current[k] is _MANY:
                    continue
                if prev is _MANY or high[s] <= limit[s]:
                    current[k] = _MANY
                else:
                    current[k] = _merge(current[k], tuple(prev[i] for i in inv))
        states.append(current)
    value = states[-1][-1]
    status = 'infeasible' if value is None else 'ambiguous' if value is _MANY else 'unique'
    return dict(status=status, exit_to_entry=list(value) if status=='unique' else None,
                received_interiors=len(x)-2, bad_budget=budget, relaxed=bool(error > 0))


def conflict(positions, times, cap, schedule, bad=1, lost=0):
    """Construct two full feasible paths and one common observation, or return None.

    Ordered paths use entrance identities. The transcript is anonymous except for
    the common slot order at each endpoint. The observation times omit known losses.
    """
    x,t = _timeseries(positions, times, cap, 0.)
    ids = _chosen(schedule, len(x))
    demand = 1 + _budget(lost) + 2*_budget(bad)
    last, _, _ = thresholds(x[None], t, cap)
    missed = violation(last[0], ids, demand)
    if not missed:
        return None
    i,j = missed
    l = max(k for k in ids if k <= i)
    r = min(k for k in ids if k >= j)
    omitted = [k for k in ids if l < k < r]
    erased = omitted[:lost]
    changed = omitted[lost:lost+bad]
    suspect = omitted[lost+bad:]
    assert max(len(changed), len(suspect)) <= bad

    # Choose one feasible dense labeling. Reconnect just the exposed gap differently.
    _, _, forward, _ = edges(x[:-1], x[1:], np.diff(t), False)
    identity = [np.arange(x.shape[1])]
    for p in forward:
        identity.append(identity[-1][p.argsort()])
    identity = np.array(identity)
    first = np.take_along_axis(x, identity.argsort(1)[:,:,None], axis=1)
    candidates = permutations_of(x.shape[1])
    speed = np.linalg.norm(x[l,None]-x[r,candidates], axis=-1).max(1)/(t[r]-t[l])
    different = (identity[r,candidates] != identity[l]).any(1)
    alt = candidates[(speed <= cap+TOL) & different][0]
    change = np.empty(x.shape[1], int)
    change[identity[r,alt]] = identity[l]
    second = first.copy()
    second[r:] = first[r:,change.argsort()]
    fraction = ((t[l+1:r]-t[l])/(t[r]-t[l]))[:,None,None]
    second[l+1:r] = (1.-fraction)*second[l] + fraction*second[r]

    seq = x.copy()
    seq[changed] = second[changed]
    remain = [k for k in ids if k not in erased]
    observed = dict(times=t[remain].tolist(), positions=seq[remain].tolist(), cap=float(cap))
    assignments = [identity[-1].tolist(), change[identity[-1]].tolist()]
    assert assignments[0] != assignments[1]
    return dict(interval=[i,j], gap=[l,r], schedule=ids, erased=erased,
                suspect_in_each=[changed,suspect], complete_times=t.tolist(),
                paths_in_entrance_order=[first.tolist(),second.tolist()],
                exit_to_entry=assignments, received=observed)


def main():
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('plan','check','conflict'))
    p.add_argument('input',type=Path,help="JSON positions, times, cap, optional error and schedule indices")
    p.add_argument('--bad',type=int,default=1,help="unknown whole-set replacements")
    p.add_argument('--lost',type=int,default=0,help="known erasures for plan and conflict")
    args = p.parse_args()
    data = json.loads(args.input.read_text(encoding='utf8'))
    inputs = (data['positions'],data['times'],float(data['cap']))
    error = float(data.get('error',0.))
    if args.mode == 'check':
        if args.lost:
            p.error("remove flagged erasures before checking, preserve original times")
        output = check(*inputs,args.bad,error)
    elif error != 0:
        p.error("offline analysis requires exact coordinates")
    elif args.mode == 'plan':
        output = plan(*inputs,args.bad,args.lost)
    else:
        ids = data.get('schedule', list(range(len(data['times']))))
        output = conflict(*inputs,ids,args.bad,args.lost)
    print(json.dumps(output,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
