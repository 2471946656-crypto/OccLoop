"""One-time scoring of locked B45.18 repair predictions. Does not call a scheduler."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
from itertools import product
import json
import math

import numpy as np

from b4518_core import ROOT, REPO, digest, dump, load, save, same
from b4518_challenge import evaluate, DIM


HERE = ROOT/'repair'
LAWS = ('F', 'D', 'FT', 'DT')
CLOCKS = ('014', '034', 'C', 'Phase', 'Memory', 'Rule', 'U', 'V')
METHODS = ('G', 'B', 'P', 'K', 'H', 'T')


def write_table(name, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    b = stream.getvalue().encode('utf8')
    target = HERE/name
    if not target.exists():
        with target.open('xb') as f:
            f.write(b)
    assert target.read_bytes() == b, name


def verify(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    frozen = json.loads((HERE/'bound.json').read_bytes())
    expected = ['design.npz', 'plan.md']
    for law, j, tag, kind in product(LAWS, range(10), 'NQ', ('raw', 'out')):
        expected.append(f'{law}_{j:02d}_{tag}_{kind}.npz')
    assert all('b45/timing/repair/'+k in frozen for k in expected)
    assert 'b4518i_score.py' in frozen and 'b45/timing/stable.py' in frozen
    for f, h in frozen.items():
        assert digest(REPO/f) == h, f
    data = load(HERE/'design.npz')
    assert len(np.unique(data['seed'])) == 400
    assert (data['keep'].reshape(20, 20).sum(1) == 18).all()
    return data


def evaluate_all(raw, out, stats):
    # Reuse the locked six-column evaluator, with a second call substituting
    # U and V for columns 2 and 3. Require identical shared rows and safeguards.
    n = np.prod(DIM)
    choices = out['choice']
    assert choices.shape == (*DIM, 6) and out['extra'].shape == (*DIM, 2)
    assert np.isin(out['extra'], [0, 1]).all()
    variant = choices.copy()
    variant[..., 2:4] = out['extra']
    a, guard, truth = evaluate(raw, out, stats)
    b, quad, alternate = evaluate(raw, {**out, 'choice':variant}, stats)
    same(truth, alternate)
    for field in guard:
        same(guard[field], quad[field])
    data = {}
    for k in a:
        same(np.take(a[k], [0, 1, 4, 5], axis=4), np.take(b[k], [0, 1, 4, 5], axis=4))
        data[k] = np.concatenate((a[k], np.take(b[k], [2, 3], axis=4)), axis=4)
    assert np.array_equal(data['loss'], 19*data['correct']+data['flipped'])
    assert data['loss'].shape == (*DIM[:4], 8, 6)
    flag = np.concatenate([choices, out['extra']], axis=-1)
    # Same numerical exposure limits, status and choices for indistinguishable
    # twins on their common sixth pair follow from the frozen action interface.
    assert flag.size == n*len(CLOCKS)
    changed = flag != flag[..., 4:5]
    data['overrides'] = changed.sum(axis=4)
    data['fallback'] = out['fallback'].sum(axis=4)
    assert not (changed[..., 6] & out['fallback']).any()
    return data, guard, truth


def summarize(meta):
    records, strata, guards, pivot = {}, [], [], []
    bad = np.zeros(400, bool)
    stats = Counter()
    for law, j in product(LAWS, range(10)):
        segment = slice(40*j, 40*j+40)
        keep = meta['keep'][segment]
        previous = None
        for panel, tag in enumerate('NQ'):
            raw, out = (load(HERE/f'{law}_{j:02d}_{tag}_{k}.npz') for k in ('raw', 'out'))
            for k in meta:
                same(meta[k][segment], raw[k])
            data, guard, truth = evaluate_all(raw, out, stats)
            if panel:
                same(truth, previous)
            previous = truth
            bad[segment] |= guard['failed'].any(axis=(1, 2, 3, 4, 5))
            choices = np.concatenate([out['choice'], out['extra']], axis=-1)
            for a, arm in enumerate('RM'):
                events = slice(4*a, 4*a+4)
                for k, v in data.items():
                    value = v[:, :, :, events].sum((1, 2, 3), dtype='i4')
                    if k not in records:
                        records[k] = np.zeros((2, 2, 400, *value.shape[1:]), dtype='i4')
                    records[k][a, panel, segment] += value
                for population, use in [('all', slice(None)), ('release', keep)]:
                    checks = {k:v[use, :, :, events] for k, v in guard.items()}
                    counts = {k:int(arr.sum()) for k, arr in checks.items() if k != 'max_error'}
                    guards.append(dict(arm=arm, panel=tag, law=law, block=j, population=population,
                                       n=checks['failed'].size, **counts,
                                       max_error=float(checks['max_error'].max())))
                # Independently reconcile every observed identical pair with the
                # sole critical event for this law. The event need not be known online.
                goal = int(law.startswith('D'))
                idx = 4*a+3*goal
                act = choices[:, :, :, idx]
                same(act[..., 0, :], act[..., 1, :])
                err = act[..., 0, :] != goal
                same(data['twins'][:, :, :, events].sum(axis=3), err)
                fallback = out['fallback'][:, :, :, idx, 0]
                same(fallback, out['fallback'][:, :, :, idx, 1])
                rescued = (err[..., 2] & ~err[..., 6])
                lost = (~err[..., 2] & err[..., 6])
                pivot.append(dict(arm=arm, panel=tag, law=law, block=j,
                                  opportunities=err[keep, ..., 0].size,
                                  fallback=int(fallback[keep].sum()), corrected=int(rescued[keep].sum()),
                                  spoiled=int(lost[keep].sum()),
                                  **{c:int(err[keep, ..., k].sum()) for k, c in enumerate(CLOCKS)}))
                t = {k:v[keep, :, :, events].sum(axis=(0, 1, 2, 3)) for k, v in data.items()}
                for k, c in enumerate(CLOCKS):
                    strata.append(dict(arm=arm, panel=tag, law=law, block=j, clock=c, n=int(keep.sum())*32,
                                       twins=int(t['twins'][k]), late=int(t['late'][k]),
                                       overrides=int(t['overrides'][k]),
                                       **{m+'20':int(t['loss'][k, h]) for h, m in enumerate(METHODS)}))
        print('REPAIR_SCORE', law, j, flush=True)
    for name, tab in [('strata', strata), ('guard', guards), ('pivotal', pivot)]:
        write_table(name+'.csv', tab)
    stats['failed_groups'] = int(bad.sum())
    stats['failed_released'] = int(bad[meta['keep']].sum())
    return dict(**records, failure=bad, seed=meta['seed'], keep=meta['keep']), stats


def numbers(group):
    rows = []
    for a, p in product(range(2), repeat=2):
        key = a, p, group['keep']
        t = {k:v[key].sum(0) for k, v in group.items() if v.ndim >= 3}
        pairs = 360*64
        for c, clock in enumerate(CLOCKS):
            twins = int(t['twins'][c])
            for k, reader in enumerate(METHODS):
                loss = int(t['loss'][c, k])
                assert loss >= 20*twins
                rows.append(dict(arm='RM'[a], panel='NQ'[p], clock=clock, reader=reader,
                    pairs=pairs, twins=twins, twin_pct=100*twins/pairs, n=2*pairs,
                    expected20=loss, error_pct=100*loss/(40*pairs), residual20=loss-20*twins,
                    late=int(t['late'][c]), overrides=int(t['overrides'][c]),
                    fallback=int(t['fallback']) if clock == 'U' else '',
                    dual=int(t['dual'][c]), query_true=int(t['status'][c]),
                    accurate=int(t['correct'][c, k]), inaccurate=int(t['flipped'][c, k])))
    return rows


def contrast(data, a, p, ref, against, index):
    is_twin = against == '-'
    key = a, p, data['keep']

    def values(clock, who):
        idx = key+(CLOCKS.index(clock),)
        if is_twin:
            return data['twins'][idx]
        return data['loss'][idx+(METHODS.index(who),)]
    v = values(ref, against)-values('U', 'H')
    scale = 360*64*(1 if is_twin else 40)
    assert v.shape == (360,)
    win, lose = int((v > 0).sum()), int((v < 0).sum())
    m = win+lose
    count = min(2**m, 2*sum(math.comb(m, k) for k in range(min(win, lose)+1)))
    source = np.random.PCG64([451812, index])
    draws = []
    for _ in range(50):
        need = 360*400
        blocks = []
        while need:
            z = source.random_raw(need)
            q = z[z >= 2**64 % 360] % 360
            blocks.append(q)
            need -= len(q)
        draws.append(v[np.concatenate(blocks).reshape(400, 360)].sum(1))
    dist = np.sort(np.concatenate(draws))
    lo, hi, total = int(dist[499]), int(dist[19499]), int(v.sum())
    verdict = 'unresolved'
    if 1360*count < 2**m:
        if min(lo, total, win-lose) > 0:
            verdict = 'better'
        if max(hi, total, win-lose) < 0:
            verdict = 'worse'
    return dict(index=index, arm='RM'[a], panel='NQ'[p], endpoint='twins' if is_twin else 'error',
                clock='U', reader='-' if is_twin else 'H', reference=ref, against=against,
                net=total, lower=lo, upper=hi, denominator=scale, gain_pp=100*total/scale,
                lower_pp=100*lo/scale, upper_pp=100*hi/scale, wins=win, losses=lose,
                ties=360-m, p=count/(2**m), verdict=verdict,
                delta_sha256=sha256(v.astype('<i4').tobytes()).hexdigest(),
                bootstrap_sha256=sha256(dist.astype('<i4').tobytes()).hexdigest())


def main(lock):
    meta = verify(lock)
    data, stats = summarize(meta)
    file = HERE/'groups.npz'
    if not file.exists():
        save(file, **data)
    with np.load(file, allow_pickle=False) as b:
        assert set(b.files) == set(data)
        for k, v in data.items():
            same(b[k], v)
    write_table('results.csv', numbers(data))
    tests = [(c, '-') for c in CLOCKS if c != 'U']
    tests += [('U', k) for k in 'GBT']+[('Phase', k) for k in 'GB']
    tests += [(c, 'H') for c in ('C', 'Phase', 'Memory', 'Rule', 'V')]
    assert len(tests) == 17
    rows = []
    for a, p in product(range(2), repeat=2):
        for c, r in tests:
            rows.append(contrast(data, a, p, c, r, len(rows)))
    assert len(rows) == 68
    write_table('contrasts.csv', rows)
    upper = -math.expm1(math.log(.05)/360) if not stats['failed_groups'] else None
    safe = not stats['failed_groups'] and upper < .01

    def passed(panels, indices):
        return safe and all(rows[i+34*a+17*p]['verdict'] == 'better'
                            for a, p, i in product(range(2), panels, indices))
    claims = dict(repair_Q=passed([1], [2, 3, 12, 13]), repair_both=passed([0, 1], [2, 3, 12, 13]),
                  memory_Q=passed([1], [4, 14]), rule_V_Q=passed([1], [6, 16]),
                  specified_all=passed([0, 1], [7, 8, 10, 11]), template_all=passed([0, 1], [9]))
    names = ['guard.csv', 'strata.csv', 'pivotal.csv', 'groups.npz', 'results.csv', 'contrasts.csv']
    summary = dict(lock=lock, **stats, passed=safe, upper95=upper, groups=400, released=360,
                   comparisons=68, claims=claims, sha256={k:digest(HERE/k) for k in names})
    dump(HERE/'summary.json', summary)
    print('REPAIR_RESULT', json.dumps(summary), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
