"""Recheck the B45.18 timing correction from locked pixels, independent of its implementation.

No corrective scheduler, synthetic renderer, score generator or online consumer
is invoked. Reuse the earlier B45.18 alternative camera and path calculations.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
from time import perf_counter

import numpy as np

from b4514_packets import references
from b4515k_verify import maps
from b4518_core import ROOT, REPO, digest, dump, load, check, same
from b4518_audit import gap, TICKETS, alternate, load_models, TIME
from b4518_optics import poses, validate, darkroom, close
from b4518_countercheck import readouts


HERE = ROOT/'repair'
ACTIONS = ['014', '034', 'C', 'Phase', 'Memory', 'Rule', 'U', 'V']
HEADS = list('GBPKHT')
LAWS = ['F', 'D', 'FT', 'DT']


def source(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    for file, want in json.loads((HERE/'bound.json').read_bytes()).items():
        assert digest(REPO/file) == want
    grid = check()
    fresh = load(HERE/'design.npz')
    for k in range(20):
        idx = slice(20*k, 20*(k+1))
        expected = 1475800000+100*k+np.random.default_rng([451801, 4, k]).permutation(20)
        same(expected, fresh['seed'][idx])
        same(np.random.default_rng([451802, 4, k]).permutation(20) < 18, fresh['keep'][idx])
    for i, seed in enumerate(fresh['seed']):
        r = np.random.default_rng([451810, seed])
        signed = [-1., 1.][r.integers(2)]
        a, b = r.random(2)
        close(fresh['profile'][i], [signed*(.04+a*.10), .46+b*.08])
        assert np.random.default_rng([451803, seed]).integers(1, 5) == fresh['flip'][i]
    avoid = [grid[k+'_seed'] for k in ['fit', 'dev', 'test']]
    avoid.append(load(ROOT/'probe'/'design.npz')['seed'])
    assert not np.isin(fresh['seed'], np.concatenate(avoid)).any()
    for file in json.loads((ROOT/'setup.json').read_bytes())['history']:
        with np.load(REPO/file, allow_pickle=False) as f:
            for k in f.files:
                if 'seed' in k.lower():
                    assert not np.isin(fresh['seed'], f[k]).any()
    return grid, fresh


def extrema(state, d, fitted):
    """Enumerate all jumps, stationary points and endpoints in feature space."""
    m, f, w = state.T
    lower, upper = (d-.125).clip(min=0.), (d+.125).clip(max=np.pi/2)
    weights = np.asarray(fitted['weights'])
    scale = np.asarray(fitted['scale'])
    normalized = weights/scale
    beta = normalized[4]+m*normalized[8]+f*normalized[9]
    points = [lower, upper]
    for cut in [.025, .05, .1]:
        points.extend([np.full_like(d, cut), np.full_like(d, np.nextafter(cut, 0.))])
    for slope, first in [(normalized[3]+normalized[5], True), (normalized[3], False)]:
        if slope != 0.:
            x = -.01-beta/slope
            points.append(np.where((x <= .1) if first else (x >= .1), x, lower))
    candidates = np.stack(points)
    x = np.clip(candidates, lower, upper)
    v = np.log(1+100*x)
    cols = np.broadcast_arrays(m, f, abs(w), x, v, np.minimum(x, .10),
                               x < .025, x < .05, v*m, v*f)
    values = np.stack(cols, axis=2)
    y = (values-fitted['mean'])/scale@weights+fitted['bias']
    return np.column_stack([y.min(0), y.max(0)])


def optical(nominal, raw, law, grid, stats):
    counts = validate(nominal, law, grid)
    stats['N_images'] += counts['prefix_images']+counts['expanded_tail_images']
    unequal = {'actual', 'counts', 'pixels', 'index', 'length', 'link'}
    assert set(nominal) == set(raw)
    for key in set(raw)-unequal:
        same(nominal[key], raw[key])
    same(nominal['actual'][:, :, [4, 10]], raw['actual'][:, :, [4, 10]])
    shifted = maps(raw)
    bars = raw['counts'].ravel()
    boundary = np.r_[0, bars.cumsum(dtype='i8')]
    assert boundary[-1] == len(raw['pixels']) == len(raw['index'])
    assert (raw['pixels'] > 0).all() and raw['index'].max() < 19200
    cursor = 0
    for i, seed in enumerate(raw['seed']):
        a, c = raw['profile'][i]
        assert .04 <= abs(a) <= .14 and .46 <= c <= .54
        assert 1.1+abs(a)*8/(1.2*np.sqrt(3)) < np.pi/1.864
        assert .65-abs(a)*8/(1.2*np.sqrt(3)) > 0. and 8*abs(a)/(.4**2) <= 7.
        points = TIME[:, None]+raw['width'][i, :, None]*np.linspace(-.5, .5, 9)

        def offset(center):
            v = abs(points-center)*2.5
            return np.where(v < 1., ((1-v)*(1+v))**2, 0.)

        early, late = offset(c), offset(1+c)
        motion = early if law[0] == 'D' else late
        omega = a*raw['parameters'][i, 2]*np.stack([motion, motion, motion*0, early+late, motion, motion])
        assert not omega[:, :5].any() and not omega[:, -1].any()
        origin = poses(nominal, i, law)
        pivot = origin.mean(axis=3, keepdims=True)
        moved = pivot+(origin-pivot)*np.exp(1j*omega[..., None])
        jitter = raw['jitter'][i, :, 0]+1j*raw['jitter'][i, :, 1]
        xy = raw['actual'][i]
        close(moved[:2, :, 4]-jitter[None, :, None], xy[..., 0]+1j*xy[..., 1])
        n = int(raw['length'][i])
        section = slice(boundary[cursor*2], boundary[(cursor+n)*2])
        row = np.repeat(np.arange(n*2), bars[cursor*2:(cursor+n)*2])
        idx = raw['index'][section]
        assert (np.diff(row*19200+idx) > 0).all()
        images = np.zeros((n*2, 19200), 'u1')
        images[row, idx] = raw['pixels'][section]
        images = images.reshape(n, 2, 19200)
        assert len({image.tobytes() for image in images}) == n
        link = raw['link'][i]-cursor
        same(np.unique(link), np.arange(n))
        for rig, cam in product(range(2), repeat=2):
            camera = (raw['hom'], shifted)[rig][i, cam]
            darkroom(camera, cam, moved, raw, i, images[link[rig]], law.endswith('T'))
        stats['Q_images'] += 300
        cursor += n
    assert cursor == len(raw['counts'])


def recount(raw, out, law, spec, models, stats):
    # This independently recomputes the old six clocks, all measured states,
    # both sets of masks, physical paths, query addresses and six decoders.
    baseline = readouts(raw, out, law, spec, models, stats)
    shape = (40, 2, 2, 8, 2)
    case = np.indices(shape).reshape(5, -1)
    i, r, mode, _, world = case
    n = len(i)
    first = alternate(raw, TICKETS[2], law, case)[0][:, 0]

    def axis(p):
        u = p[..., 1, :]-p[..., 0, :]
        return u[..., 0]+1j*u[..., 1]

    entry = axis(out['prefix'][i, r, 4])
    now = axis(out['tail'][first])
    state = out['state'][i, r]
    d = .5*abs(np.angle((now/entry)**2*np.exp(-.75j*state[:, 2])))
    limits = extrema(state, d, spec['timing']['C'])
    gap(d, out['deviation'].ravel(), stats, 'deviation', 1.e-12)
    gap(limits, out['limits'].reshape(n, 2), stats, 'limits', 1.e-9)
    memory = state[:, 0] >= 0.
    decision = np.where(limits[:, 0] > 1.e-9, True, np.where(limits[:, 1] < -1.e-9, False, memory))
    fallback = ~((limits[:, 0] > 1.e-9) | (limits[:, 1] < -1.e-9))
    rule = memory & (np.maximum(d-.125, 0.) <= .05)
    same(fallback, out['fallback'].ravel())
    same(np.column_stack([decision, rule]), out['extra'].reshape(n, 2))
    old = out['choice'].reshape(n, 6)
    same(memory, old[:, 4])
    same(decision[~fallback], old[~fallback, 2])
    pick = np.column_stack([old, decision, rule]).astype(int)
    stats['timing_checks'] += n
    info = []
    check_y = None
    for idx, ticket in enumerate((TICKETS[2], TICKETS[5])):
        refs, rot = alternate(raw, ticket, law, case)
        same(first, refs[:, 0])
        x = np.concatenate([out['prefix'][i, r], out['tail'][refs]], 1)
        check = references(dict(center=x, actual=raw['actual'][i, world][:, ticket],
                                rotation=rot, envelope=raw['envelope'][i]))
        label = check['truth']
        if check_y is not None:
            same(label, check_y)
        check_y = label
        bits = out['policies'].reshape(n, 2, 6, 2)[:, idx]
        mask = out['mask'].reshape(n, 2)[:, idx]
        address = out['address'].reshape(n, 2)[:, idx]
        assert (mask > 0).all() and out['available'].all()
        assert ((mask[:, None, None] & (1 << bits)) > 0).all()
        correct_status = (mode == 1) & (address+1 == raw['flip'][i])
        wrong = bits != label[:, None, None]
        clean = np.where(correct_status[:, None], wrong[..., 1], wrong[..., 0])
        flip = np.where(correct_status[:, None], wrong[..., 0], wrong[..., 1])
        tied = (refs[::2] == refs[1::2]).all(1)
        same(bits[::2][tied], bits[1::2][tied])
        same(address[::2][tied], address[1::2][tied])
        costs = out['cost'].reshape(n, 2, 4)[:, idx]
        tied_cost = np.sort(costs, axis=1)[:, 1] <= costs.min(1)+1.e-12
        stats['true_paths'] += int(check['true_paths'].sum())
        info.append(dict(correct=clean, flipped=flip, loss=19*clean+flip, dual=mask == 3,
                         twins=tied.repeat(2), status=correct_status, tie=tied_cost))

    def reduce(v):
        return v.reshape(40, 2, 2, 2, 4, -1, *v.shape[1:]).sum((1, 2, 4, 5)).swapaxes(0, 1)

    results = dict(late=reduce(pick), overrides=reduce(pick != memory[:, None]), fallback=reduce(fallback))
    for key in info[0]:
        z = np.stack([d[key] for d in info], 1)[np.arange(n)[:, None], pick]
        if key == 'twins':
            z = z[::2] & (pick[::2] == pick[1::2])
        results[key] = reduce(z)
    for k, v in baseline.items():
        same(results[k][:, :, :6], v)
    return results


def table(name):
    with (HERE/(name+'.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def statistics(data, summary):
    for name, h in summary['sha256'].items():
        assert digest(HERE/name) == h
    assert not data['failure'].any() and not summary['failed_groups'] and summary['passed']
    assert summary['upper95'] < .01 and abs((1-summary['upper95'])**360-.05) < 1.e-12
    assert summary['released'] == data['keep'].sum() == 360
    blocks = set(product('RM', 'NQ', LAWS, range(10)))

    def key(row):
        return row['arm'], row['panel'], row['law'], int(row['block'])

    audits = set(product(blocks, ('all', 'release')))
    paths = 0
    for row in table('guard'):
        audits.remove((key(row), row['population']))
        everyone = row['population'] == 'all'
        assert int(row['n']) == (40 if everyone else 36)*64 and float(row['max_error']) <= .02
        assert all(int(row[k]) == 0 for k in ['invalid', 'empty', 'excluded', 'erased', 'outside', 'failed'])
        if everyone:
            paths += int(row['paths'])
    assert not audits
    checks = set(product(blocks, ACTIONS))
    agg = Counter()
    for row in table('strata'):
        a, t, law, j = key(row)
        tick = row['clock']
        checks.remove(((a, t, law, j), tick))
        assert int(row['n']) == 36*32
        for k in ['twins', 'late', 'overrides', *(tag+'20' for tag in HEADS)]:
            agg[a, t, j, tick, k] += int(row[k])
    assert not checks
    pivotal = Counter()
    for row in table('pivotal'):
        a, t, law, j = key(row)
        blocks.remove((a, t, law, j))
        assert int(row['opportunities']) == 36*4
        assert int(row['corrected'])-int(row['spoiled']) == int(row['C'])-int(row['U'])
        for tick in ACTIONS:
            pivotal[a, t, j, tick] += int(row[tick])
    assert not blocks
    cells = set(product('RM', 'NQ', ACTIONS, HEADS))
    for row in table('results'):
        a, t, c, d = [row[k] for k in ('arm', 'panel', 'clock', 'reader')]
        cells.remove((a, t, c, d))
        loc = ('RM'.index(a), 'NQ'.index(t), data['keep'])
        idx = loc+(ACTIONS.index(c),)
        ix = idx+(HEADS.index(d),)
        cost = data['loss'][ix]
        twin = data['twins'][idx]
        assert (cost >= 20*twin).all()
        assert int(row['pairs']) == 23040 and int(row['n']) == 46080
        assert int(row['expected20']) == cost.sum() == 19*int(row['accurate'])+int(row['inaccurate'])
        assert int(row['residual20']) == cost.sum()-20*twin.sum()
        assert abs(float(row['error_pct'])-cost.sum()/9216) < 1.e-12
        assert abs(float(row['twin_pct'])-twin.sum()*100/23040) < 1.e-12
        assert int(row['accurate']) == data['correct'][ix].sum()
        assert int(row['inaccurate']) == data['flipped'][ix].sum()
        if c == 'U':
            assert int(row['fallback']) == data['fallback'][loc].sum()
        for field, data_field in [('dual', 'dual'), ('late', 'late'), ('twins', 'twins'),
                                  ('query_true', 'status'), ('overrides', 'overrides')]:
            assert int(row[field]) == data[data_field][idx].sum()
        for k, values in [(d+'20', cost), ('twins', twin), ('overrides', data['overrides'][idx]),
                          ('late', data['late'][idx])]:
            for j, v in enumerate(values.reshape(10, 36).sum(1)):
                assert agg[a, t, j, c, k] == v
                if k == 'twins':
                    assert pivotal[a, t, j, c] == v
    assert not cells
    order = [('014', '-'), ('034', '-'), ('C', '-'), ('Phase', '-'), ('Memory', '-'),
             ('Rule', '-'), ('V', '-'), ('U', 'G'), ('U', 'B'), ('U', 'T'), ('Phase', 'G'),
             ('Phase', 'B'), ('C', 'H'), ('Phase', 'H'), ('Memory', 'H'), ('Rule', 'H'), ('V', 'H')]
    rows = table('contrasts')
    assert len(rows) == 68
    decisions = {}
    for index, row in enumerate(rows):
        arm, panel = 'RM'[index//34], 'NQ'[(index//17) % 2]
        ref, method = order[index % 17]
        assert int(row['index']) == index
        assert (arm, panel, ref, method) == tuple(row[k] for k in ['arm', 'panel', 'reference', 'against'])
        assert row['clock'] == 'U' and row['reader'] == ('-' if method == '-' else 'H')
        case = 'RM'.index(arm), 'NQ'.index(panel), data['keep']

        def component(tick, tag):
            pos = case+(ACTIONS.index(tick),)
            if method == '-':
                return data['twins'][pos]
            return data['loss'][pos+(HEADS.index(tag),)]

        v = component(ref, method)-component('U', 'H')
        assert sha256(v.astype('<i4').tobytes()).hexdigest() == row['delta_sha256']
        a, b = int((v > 0).sum()), int((v < 0).sum())
        assert [a, b, 360-a-b] == [int(row[k]) for k in ('wins', 'losses', 'ties')]
        coeff = acc = 1
        for j in range(1, min(a, b)+1):
            coeff = coeff*(a+b+1-j)//j
            acc += coeff
        p = min(1., 2*acc/(1 << (a+b)))
        assert float(row['p']) == p
        source = np.random.PCG64([451812, index])
        values = []
        for _ in range(100):
            seq = source.random_raw(72000)
            seq = seq[seq >= 2**64 % 360]
            while len(seq) < 72000:
                part = source.random_raw(72000-len(seq))
                seq = np.r_[seq, part[part >= 2**64 % 360]]
            values.extend(v[np.remainder(seq, 360).reshape(200, 360)].sum(axis=1).tolist())
        values.sort()
        assert sha256(np.asarray(values, dtype='<i4').tobytes()).hexdigest() == row['bootstrap_sha256']
        denom = 23040 if method == '-' else 46080*20
        assert denom == int(row['denominator'])
        for u, name, perc in [(int(sum(map(int, v))), 'net', 'gain_pp'),
                              (values[499], 'lower', 'lower_pp'), (values[19499], 'upper', 'upper_pp')]:
            assert u == int(row[name]) and abs(float(row[perc])-100*u/denom) < 1.e-12
        label = 'unresolved'
        if p < .05/68 and a > b and v.sum() > 0 and values[499] > 0:
            label = 'better'
        if p < .05/68 and a < b and v.sum() < 0 and values[19499] < 0:
            label = 'worse'
        assert label == row['verdict']
        decisions[arm, panel, ref, method] = label == 'better'

    def all_ok(tags, comparisons):
        return all(decisions[a, t, c, r] for a in 'RM' for t in tags for c, r in comparisons)

    def both(tags, clocks):
        return all_ok(tags, list(product(clocks, ['-', 'H'])))
    claims = dict(repair_Q=both('Q', ['C', 'Phase']), repair_both=both('NQ', ['C', 'Phase']),
                  memory_Q=both('Q', ['Memory']), rule_V_Q=both('Q', ['V']),
                  specified_all=all_ok('NQ', list(product(['U', 'Phase'], 'GB'))),
                  template_all=all_ok('NQ', [('U', 'T')]))
    assert claims == summary['claims']
    return paths


def review(lock, start, stop, law, tables_only):
    grid, held = source(lock)
    data = load(HERE/'groups.npz')
    for tag in ['seed', 'keep']:
        same(data[tag], held[tag])
    assert not data['failure'].any()
    summary = json.loads((HERE/'summary.json').read_bytes())
    assert summary['lock'] == lock
    complete = start == 0 and stop == 10 and not law
    if tables_only or complete:
        paths = statistics(data, summary)
        print('REPAIR_TABLES', paths, 'paths, 68 contrasts', flush=True)
    if tables_only:
        return
    stats = Counter()
    spec = json.loads((ROOT/'model.json').read_bytes())
    models = load_models()
    for j in range(start, stop):
        begin = perf_counter()
        span = slice(j*40, (j+1)*40)
        totals = {}
        for name in LAWS:
            if law and name != law:
                continue

            def get(panel, what):
                return load(HERE/f'{name}_{j:02d}_{panel}_{what}.npz')

            x, y = get('N', 'raw'), get('Q', 'raw')
            for k in held:
                same(held[k][span], x[k])
            optical(x, y, name, grid, stats)
            for p, raw in enumerate((x, y)):
                values = recount(raw, get('NQ'[p], 'out'), name, spec, models, stats)
                for k, v in values.items():
                    if (p, k) not in totals:
                        totals[p, k] = np.zeros_like(v)
                    totals[p, k] += v
        if not law:
            for (p, k), v in totals.items():
                same(v, data[k][:, p, span])
        print('REPAIR_REPLAY', j, stats['packets'], round(perf_counter()-begin, 2), flush=True)
    if complete:
        assert stats['true_paths'] == paths
        assert stats['packets'] == 409600 and stats['timing_checks'] == 204800
        dump(HERE/'review.json', dict(manifest=lock, exact_at_original_margin=True, contrasts=68, **stats))
    print('REPAIR_REVIEW', dict(stats), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int, default=10)
    parser.add_argument('--law', choices=LAWS)
    parser.add_argument('--tables-only', action='store_true')
    args = parser.parse_args()
    review(args.lock, args.start, args.stop, args.law, args.tables_only)
