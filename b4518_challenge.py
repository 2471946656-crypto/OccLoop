"""B45.18 stress scoring with a second template calculation and independent label convention."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import csv
import io
import json
import math
import numpy as np
from b4514_verify import labels
from b4518_core import REPO, ROOT, SIZE, dump, save, load, same, digest

DEST = ROOT/'probe'
LAWS = ('F', 'D', 'FT', 'DT')
SLOTS = np.array([[0, 1, 2, 3, 4, 5, 6, 9, 10], [0, 1, 2, 3, 4, 5, 8, 9, 10]])
TIMES = np.array([-1, -.75, -.5, -.25, 0., .375, .75, 1., 1.25, 1.625, 2.])
NAMES = ['014', '034', 'C', 'Phase', 'Memory', 'Rule']
METHODS = ['G', 'B', 'P', 'K', 'H', 'T']
DIM = (40, 2, 2, 8, 2)


def csv_file(name, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    v = buffer.getvalue().encode()
    p = DEST/name
    if not p.exists():
        with p.open('xb') as f:
            f.write(v)
    assert p.read_bytes() == v


def bound(lock):
    assert __debug__ and lock == digest(DEST/'bound.json')
    ledger = json.loads((DEST/'bound.json').read_bytes())
    assert len(ledger) == 165
    for path, h in ledger.items():
        assert digest(REPO/path) == h, path
    return load(DEST/'design.npz')


def files(law, j, p):
    return [load(DEST/f'{law}_{j:02d}_{p}_{k}.npz') for k in ('raw', 'out')]


def independent_template(x, late, mask):
    """Closed-form angles for exactly the two prespecified slates, no pulse integration."""
    d = x[:, :, 1]-x[:, :, 0]
    axis = d[:, :, 0]+1j*d[:, :, 1]
    signed = np.unwrap(np.angle(axis[:, :4]**2), axis=1)
    direction = np.sign(signed[:, -1]-signed[:, 0])
    assert (direction != 0).all()
    ratio = axis[:, 5:]/axis[:, 4:5]
    z = ratio/abs(ratio)
    z[direction < 0] = z[direction < 0].conj()
    speed = (.5*np.angle(z[:, 3]**2)+np.pi/2)/.983
    d = speed.clip(.8, 1.1)
    f = speed.clip(.65, 1.05)
    peak = np.pi/1.864
    costs = []
    for side in (1, -1):
        early = np.full(len(z), side*.358*peak)
        mid = f*.233+side*np.pi/2 if late else np.full(len(z), side*.716*peak)
        last = f*.608+side*np.pi/2
        costs.append(np.stack([early, mid, last], axis=1))
    for side in (1, -1):
        mid = .983*d+side*.216*peak if late else .75*d
        costs.append(np.column_stack([.375*d, mid, .983*d+side*.574*peak]))
    delta = .5*np.angle((z[:, None, :3]*np.exp(-1j*np.stack(costs, axis=1)))**2)
    error = np.sum(delta**2, axis=2)-np.max(delta**2, axis=2)
    tied = error <= error.min(1, keepdims=True)+1.e-12
    side = tied.argmax(1)
    pred = (z[:, 3].real < 0) ^ (side % 2 == 0)
    return np.where(mask == 3, pred, mask == 2), error, tied.sum(1) > 1


def index(slots, raw, case):
    i, rig, mode, event, world = case
    miss = np.take([5, 6, 8, 9], event % 4)
    frames = []
    for k in (5, 6, 7, 8):
        execution = (mode == 1) & (raw['flip'][i] == k-4)
        src = np.where(miss == slots[k], 2+event//4, world)
        frames.append(raw['link'][i, rig, execution.astype(int), src, slots[k]-5])
    return np.stack(frames, axis=1), slots == miss[:, None]


def evaluate(raw, pred, stats):
    case = np.indices(DIM).reshape(5, -1)
    i, rig, mode, _, w = case
    n = len(i)
    tab = {k:v.reshape(n, *v.shape[5:]) for k, v in pred.items() if v.shape[:5] == DIM}
    choices = tab['choice']
    assert choices.shape == (n, 6) and not choices[:, 0].any() and choices[:, 1].all()
    records, twins, guard, truth, first = [], [], [], [], None
    for k, slots in enumerate(SLOTS):
        ids, excluded = index(slots, raw, case)
        if first is not None:
            same(ids[:, 0], first)
        first = ids[:, 0]
        x = np.concatenate([pred['prefix'][i, rig], pred['tail'][ids]], axis=1)
        y, paths, intended, pos = labels(x, raw['actual'][i, w][:, slots], excluded)
        truth.append(y)
        valid = tab['cuts'][:, k] % 4 == 0
        mask = valid[:, ::2].any(1).astype('i1')+2*valid[:, 1::2].any(1)
        same(mask, tab['mask'][:, k])
        answers = tab['policies'][:, k]
        template, values, tied = independent_template(x, k, mask)
        delta = float(abs(tab['cost'][:, k]-values).max())
        assert delta < 1.e-10
        stats['max_template_gap'] = max(stats['max_template_gap'], delta)
        same(answers[:, -1, 0], template)
        same(answers[:, [1, 3, 4, 5], 0], answers[:, [1, 3, 4, 5], 1])
        q = tab['address'][:, k]
        assert np.isin(q, range(4)).all()
        status = (mode == 1) & (raw['flip'][i] == q+1)
        t = (ids[::2] == ids[1::2]).all(1)
        assert (y[::2] != y[1::2]).all()
        for value in [q, status, answers]:
            same(value[::2][t], value[1::2][t])
        twins.append(t)
        bad = dict(invalid=(pos > .02) | ~intended.any(1) | ~tab['available'][:, k],
                   empty=mask == 0, excluded=(mask & (1 << y)) == 0,
                   erased=(paths & ~valid).sum(1),
                   outside=((mask[:, None, None] & (1 << answers)) == 0).sum((1, 2)))
        failed = np.stack(list(bad.values())).any(0)
        bad.update(failed=failed, paths=paths.sum(1), dual=mask == 3, max_error=pos)
        guard.append(bad)
        error = answers != y[:, None, None]
        right = np.where(status[:, None], error[:, :, 1], error[:, :, 0])
        wrong = np.where(status[:, None], error[:, :, 0], error[:, :, 1])
        records.append(dict(loss=19*right+wrong, correct=right, flipped=wrong,
                            dual=mask == 3, tie=tied, status=status))
    same(truth[0], truth[1])
    twins = np.column_stack(twins)
    coupled = ((choices[::2] == choices[1::2]) &
               np.take_along_axis(twins, choices[::2], axis=1))
    def collect(key):
        v = np.stack([r[key] for r in records], axis=1)[np.arange(n)[:, None], choices].astype('i4')
        return v[::2]+v[1::2]
    result = {k:collect(k) for k in records[0]}
    assert (result['loss'][coupled] == 20).all()
    result.update(twins=coupled, late=choices[::2]+choices[1::2])
    return ({k:v.reshape(*DIM[:4], *v.shape[1:]) for k, v in result.items()},
            {k:np.stack([v[k] for v in guard], axis=1).reshape(*DIM, 2) for k in guard[0]},
            truth[0])


def summarize(grid):
    totals, retention, by_law, stats = {}, [], [], Counter()
    failure = np.zeros(400, bool)
    for law in LAWS:
        for j in range(10):
            chunk = slice(SIZE*j, SIZE*(j+1))
            keep = grid['keep'][chunk]
            first = None
            for h, p in enumerate('NS'):
                raw, pred = files(law, j, p)
                for k, v in grid.items():
                    same(raw[k], v[chunk])
                data, health, truth = evaluate(raw, pred, stats)
                if first is None:
                    first = truth
                else:
                    same(truth, first)
                failure[chunk] |= health['failed'].any((1, 2, 3, 4, 5))
                for a, arm in enumerate('RM'):
                    sl = slice(4*a, 4*(a+1))
                    for k, v in data.items():
                        agg = v[:, :, :, sl].sum((1, 2, 3), dtype='i4')
                        if k not in totals:
                            totals[k] = np.zeros((2, 2, 400, *agg.shape[1:]), dtype='i4')
                        totals[k][a, h, chunk] += agg
                    for population, use in [('all', slice(None)), ('release', keep)]:
                        scope = {k:v[use, :, :, sl] for k, v in health.items()}
                        counts = {k:int(v.sum()) for k, v in scope.items() if k != 'max_error'}
                        retention.append(dict(arm=arm, panel=p, law=law, block=j, population=population,
                            n=scope['failed'].size, **counts, max_error=float(scope['max_error'].max())))
                    f = {k:v[keep, :, :, sl].sum((0, 1, 2, 3), dtype='i8') for k, v in data.items()}
                    for c, name in enumerate(NAMES):
                        by_law.append(dict(arm=arm, panel=p, law=law, block=j, clock=name,
                            pairs=int(keep.sum())*16, twins=int(f['twins'][c]), late=int(f['late'][c]),
                            **{m+'20':int(f['loss'][c, d]) for d, m in enumerate(METHODS)}))
            print('STRESS_SCORE', law, j, flush=True)
    stats['failed_groups'] = int(failure.sum())
    stats['failed_released'] = int(failure[grid['keep']].sum())
    csv_file('guard.csv', retention)
    csv_file('strata.csv', by_law)
    totals.update(keep=grid['keep'], seed=grid['seed'], failure=failure)
    return totals, stats


def table(group):
    rows = []
    available = group['keep']
    pairs = 360*64
    for ai, arm in enumerate('RM'):
        for t, panel in enumerate('NS'):
            v = {k:d[ai, t, available].sum(0) for k, d in group.items() if d.ndim >= 4}
            for j, clock in enumerate(NAMES):
                for k, name in enumerate(METHODS):
                    loss = int(v['loss'][j, k])
                    twins = int(v['twins'][j])
                    assert loss >= 20*twins
                    rows.append(dict(arm=arm, panel=panel, clock=clock, reader=name, pairs=pairs,
                        twins=twins, twin_pct=100*twins/pairs, n=2*pairs, expected20=loss,
                        error_pct=100*loss/(40*pairs), residual20=loss-20*twins,
                        late=int(v['late'][j]), template_tie=int(v['tie'][j]),
                        dual=int(v['dual'][j]), query_true=int(v['status'][j]),
                        accurate=int(v['correct'][j, k]), inaccurate=int(v['flipped'][j, k])))
    return rows


def comparison(totals):
    rows = []
    released = totals['keep']
    def add(arm, panel, baseline, clock, reader):
        index = len(rows)
        other = 'twins' if reader == '-' else 'error'
        def value(mode, method, tag):
            q = 'RM'.index(arm), 'NS'.index(mode), released, NAMES.index(method)
            if tag == '-':
                return totals['twins'][q]
            return totals['loss'][q+(METHODS.index(tag),)]
        a = '-' if reader == '-' else 'H'
        v = value(baseline, clock, reader)-value(panel, 'C', a)
        assert len(v) == 360
        size = 360*(64 if other == 'twins' else 2560)
        plus, minus = int((v > 0).sum()), int((v < 0).sum())
        m = plus+minus
        count = min(2**m, 2*sum(math.comb(m, j) for j in range(1+min(plus, minus))))
        source = np.random.PCG64([451809, index])
        left = (1 << 64) % 360
        scores = []
        for _ in range(40):
            n = 500*360
            part = []
            while n:
                z = source.random_raw(n)
                part.append(z[z >= left] % 360)
                n -= len(part[-1])
            scores.append(v[np.concatenate(part).reshape(500, 360)].sum(1))
        order = np.sort(np.concatenate(scores))
        lo, hi, total = int(order[499]), int(order[19499]), int(v.sum())
        sign = 'unresolved'
        if 720*count < 2**m:
            if lo > 0 and total > 0 and plus > minus:
                sign = 'better'
            if hi < 0 and total < 0 and plus < minus:
                sign = 'worse'
        rows.append(dict(index=index, arm=arm, panel=panel, clock='C', reader=a, endpoint=other,
            reference_panel=baseline, reference=clock, against=reader, denominator=size,
            net=total, lower=lo, upper=hi, gain_pp=100*total/size, lower_pp=100*lo/size,
            upper_pp=100*hi/size, wins=plus, losses=minus, ties=360-m, p=count/(2**m), verdict=sign,
            delta_sha256=sha256(v.astype('<i4').tobytes()).hexdigest(),
            bootstrap_sha256=sha256(order.astype('<i4').tobytes()).hexdigest()))
    for a in 'RM':
        for p in 'NS':
            for s in ['014', '034']:
                add(a, p, p, s, '-')
            for k in 'GBT':
                add(a, p, p, 'C', k)
            for k in 'GBH':
                add(a, p, p, 'Phase', k)
    for a in 'RM':
        add(a, 'S', 'N', 'C', '-')
        add(a, 'S', 'N', 'C', 'H')
    assert len(rows) == 36
    return rows


def main(lock):
    grid = bound(lock)
    assert len(grid['seed']) == 400 and grid['keep'].sum() == 360
    totals, stats = summarize(grid)
    target = DEST/'groups.npz'
    if not target.exists():
        save(target, **totals)
    with np.load(target) as f:
        for k, v in totals.items():
            same(f[k], v)
    rows = comparison(totals)
    csv_file('results.csv', table(totals))
    csv_file('contrasts.csv', rows)
    upper = -math.expm1(math.log(.05)/360) if not stats['failed_groups'] else None
    safe = not stats['failed_groups'] and upper < .01
    def passes(keys):
        return safe and all(rows[i+offset]['verdict'] == 'better' for i in keys for offset in [8, 24])
    names = ['guard.csv', 'strata.csv', 'groups.npz', 'results.csv', 'contrasts.csv']
    verdict = dict(lock=lock, **stats, upper95=upper, passed=safe, groups=400, released=360,
                   shifted_specified=passes([2, 3, 5, 6]), shifted_template=passes([4]),
                   shifted_fixed=passes([0, 1]), sha256={k:digest(DEST/k) for k in names})
    dump(DEST/'summary.json', verdict)
    print('B4518_STRESS', json.dumps(verdict), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock', required=True)
    main(p.parse_args().lock)
