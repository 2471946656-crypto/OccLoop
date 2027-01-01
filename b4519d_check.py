"""Independent full B45.19d replay. No B45.19d fitter, predictor or scorer imports."""
import argparse
from collections import Counter
import csv
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np

from b4518_core import ROOT, REPO, check, digest, load, dump, same
import b4518_optics as optics
import b4518d_audit as review
import b4519_check as risk
import b4519c_check as prior
from b4519d_optics import HERE, trajectory, remeasure
from b4519d_replay import costs, NAMES

LAWS = 'F D FT DT FC DC FCT DCT'.split()
HEADS = prior.HEADS+NAMES
TYPES = prior.TYPES
CLOCKS = prior.CLOCKS


def read(name):
    return json.loads((HERE/name).read_bytes())


def tables(g, meta):
    reads = {}
    for name in ('results', 'mixture', 'bounds', 'safety'):
        with (HERE/(name+'.csv')).open(encoding='utf8', newline='') as f:
            reads[name] = list(csv.DictReader(f))
    assert [len(x) for x in reads.values()] == [15*6*27, 81, 54, 64]
    released = np.flatnonzero(g['keep'])
    sums = {}
    cols = dict(wrong20='loss', conflict20='inside', saved20='saved', lost20='lost',
                response='response', correct_bit_wrong='perfect', flipped_bit_wrong='inverted')
    labels = ['All', 'Independent', 'Common', 'Original', 'Short', 'First', 'Second',
              'Standard', 'Degraded', 'Same', 'Different', *TYPES]
    for name in labels:
        sub = released
        if name in ('Original', 'Short'):
            sub = sub[g['short'][sub] == (name == 'Short')]
        a = {'Independent':[0, 1, 2, 3], 'Common':[4, 5, 6, 7],
             'First':[0, 2, 4, 6], 'Second':[1, 3, 5, 7],
             'Standard':[0, 1, 4, 5], 'Degraded':[2, 3, 6, 7]}.get(name, range(8))
        b = [TYPES.index(name)] if name in TYPES else range(4)
        c = {'Same':[0], 'Different':[1]}.get(name, range(2))
        select = np.ix_(sub, a, b, c)
        for key in ('late', 'dual', 'fallback', 'gate', 'n', *cols.values()):
            sums[name, key] = g[key][select].sum((0, 1, 2, 3), dtype='i8')
    seen = set()
    for row in reads['results']:
        s = row['subset']
        t, h = CLOCKS.index(row['clock']), HEADS.index(row['reader'])
        seen.add((s, t, h))
        for col in ['n', 'late', 'dual', 'fallback', 'conflicts']:
            assert int(row[col]) == sums[s, 'gate' if col == 'conflicts' else col][t]
        for col, key in cols.items():
            assert int(row[col]) == sums[s, key][t, h]
        assert float(row['pct']) == int(row['wrong20'])*5/int(row['n'])
        if int(row['conflicts']):
            assert float(row['conflict_pct']) == int(row['conflict20'])*5/int(row['conflicts'])
        else:
            assert row['conflict_pct'] == ''
    assert len(seen) == len(reads['results'])
    seen.clear()
    for row in reads['mixture']:
        h, q = HEADS.index(row['reader']), int(row['opposite_pct'])/100.
        assert q in (.25, .5, .75) and int(row['n']) == 73728
        seen.add((q, h))
        for key in ['wrong20', 'conflict20', 'saved20', 'lost20']:
            total = 0.
            for arm in TYPES:
                mass = q**arm.count('O')*(1-q)**arm.count('P')
                total += mass*sums[arm, cols[key]][5, h]
            assert int(row[key[:-2]+'320']) == total*16
        assert float(row['pct']) == int(row['wrong320'])/320/73728*100
    assert len(seen) == 81
    seen.clear()
    for row in reads['bounds']:
        k = CLOCKS.index(row['clock'])
        num = [LAWS.index(row['law'])] if row['law'] != 'All' else range(8)
        assert int(row['n']) == len(num)*36864
        seen.add((k, row['law']))
        expected = g['bounds'][released][:, num, k].sum((0, 1))
        same(expected, [int(row[key]) for key in meta['bounds']])
    assert len(seen) == 54
    guard = {}
    for row in reads['safety']:
        guard[int(row['shard']), row['law'], int(row['block']), row['subset']] = row
    assert len(guard) == 64
    for group in ['all', 'released']:
        section = [row for row in guard.values() if row['subset'] == group]
        n = 80 if group == 'all' else 72
        record = meta[group]
        assert len(section) == 32 and n == record['groups']
        failures = g['failure'] if group == 'all' else g['failure'][released]
        assert record['group_failure'] == int(failures.sum())
        for key in ['alarm', 'outside', 'failed', 'invalid', 'excluded', 'erased', 'paths', 'packets']:
            assert sum(int(row[key]) for row in section) == record[key]
        assert max(float(row['max_error']) for row in section) == record['max_error']
        if not record['group_failure']:
            assert 1-.05**(1/n) == record['upper95_if_zero']
    return {k:len(v) for k, v in reads.items()}, guard


def safety(results, raw, out, truth, guard, shard, law, block):
    assert len(results) == 4
    flags = []
    for k in (0, 1):
        bad, count, missed, err = [], [], [], []
        for h in (0, 1):
            y, paths, good, distance = results[2*k+h]
            same(y, truth)
            erased = paths & (out['cuts'][:, k, h] % 4 != 0)
            missing = (out['separate'][:, k, h] & (1 << y)) == 0
            bad.append(missing | erased.any(1) | ~good.any(1) | (distance > .02))
            count.append(paths.sum(1))
            missed.append(erased.sum(1))
            err.append(distance)
        alarm = out['alarm'][:, k]
        veto = (out['mask'][:, k] & (1 << y)) == 0
        invalid = bad[0] | bad[1]
        flags.append(dict(invalid=invalid, alarm=alarm, excluded=veto,
                          failed=invalid | alarm | veto, paths=count[0]+count[1],
                          erased=missed[0]+missed[1], max_error=np.maximum(*err)))
    for name in ('all', 'released'):
        allowed = raw['keep'][prior.I] if name == 'released' else prior.I >= 0
        row = guard[shard, law, block, name]
        assert int(row['outside']) == 0 and 2*allowed.sum() == int(row['packets'])
        for key in flags[0]:
            if key == 'max_error':
                assert abs(max(a[key][allowed].max() for a in flags)-float(row[key])) < 1.e-10
            else:
                assert sum(a[key][allowed].sum() for a in flags) == int(row[key])


def replay(j, num, g, guard, base, models, selector, role, grid, params):
    part = slice(j*40, j*40+40)
    law = LAWS[num]
    stats = Counter()
    raw = load(HERE/f'{law}_{j:02d}_raw.npz')
    for key in ['seed', 'keep', 'flip', 'short']:
        same(raw[key], g[key][part])
    with patch.object(optics, 'poses', trajectory):
        report = optics.validate(raw, law, grid)
    stats['images'] += report['prefix_images']+report['expanded_tail_images']
    pixels = risk.symbols([raw])[0]
    photo = remeasure(raw, stats)
    errors, items = [], []
    for block, suffix in enumerate(['same', 'cross']):
        out = load(HERE/f'{law}_{j:02d}_{suffix}.npz')
        data = {k:v[part, num, block*2:block*2+2] for k, v in g.items()
                if k not in ('seed', 'keep', 'flip', 'short', 'bounds', 'failure')}
        old = dict(data, loss=data['loss'][..., :18])
        # The prior auditor's phase flag uses L or R for a split after 1 s.
        phase = 'F' if law[0] == 'F' else 'L'
        results = []
        fn = review.labels
        def capture(*args):
            ans = fn(*args)
            results.append(ans)
            return ans
        with patch.object(review, 'labels', capture):
            bad, bundle = prior.one_block(raw, out, block, old, base, models, selector, role,
                                          stats, phase, pixels)
        y, clock = bundle[:2]
        safety(results, raw, out, y, guard, j, law, block)
        costs(raw, out, block, y, clock, params, photo, data, stats)
        errors.append(bad)
        items.append(bundle)
    prior.pixel_check(items, g['bounds'][part, num], law, stats)
    values = {k:v.item() if isinstance(v, np.generic) else v for k, v in stats.items()}
    return dict(stats=values, failures=np.logical_or.reduce(errors).tolist())


def verify(lock, redo):
    if not __debug__ or digest(HERE/'bound.json') != lock:
        raise ValueError('A specific published lock and enabled assertions are required')
    for name, h in read('bound.json').items():
        assert digest(REPO/name) == h, name
    record, params = read('summary.json'), read('weights.json')
    g = load(HERE/'groups.npz')
    assert record['lock'] == lock and record['heads'] == HEADS and record['clocks'] == CLOCKS
    assert record['arms'] == TYPES and record['laws'] == LAWS
    for key, value in load(HERE/'design.npz').items():
        same(g[key], value)
    sizes, guard = tables(g, record)
    print('JOINT_TABLES', sizes, flush=True)
    models, grid = review.load_models(), check()
    base = json.loads((ROOT/'model.json').read_bytes())
    dual = json.loads((ROOT/'dual/trained.json').read_bytes())
    base['heads'] = [base['reader'], dual['K'], dual['J']]
    selector = json.loads((ROOT/'risk/selector.json').read_bytes())
    role = json.loads((ROOT/'role/trained.json').read_bytes())
    code = {f:digest(REPO/f) for f in ['b4519d_check.py', 'b4519d_optics.py', 'b4519d_replay.py',
                                       'b4519c_check.py', 'b4519b_check.py', 'b4519_check.py',
                                       'b4518d_audit.py', 'b4518_optics.py', 'b4518_audit.py']}
    overall = Counter()
    for j in range(2):
        failures = np.zeros(40, bool)
        for num, law in enumerate(LAWS):
            path = HERE/f'audit_{j:02d}_{law}.json'
            seal = dict(lock=lock, groups=digest(HERE/'groups.npz'), shard=j, law=law,
                        guard=digest(HERE/'safety.csv'), auditor=code)
            if redo or not path.exists():
                t = perf_counter()
                info = replay(j, num, g, guard, base, models, selector, role, grid, params)
                dump(path, dict(**seal, **info))
                print('JOINT_AUDIT', j, law, round(perf_counter()-t, 2), flush=True)
            stored = read(path.name)
            vals = stored.pop('stats')
            failures |= stored.pop('failures')
            assert stored == seal
            for key, value in vals.items():
                if key.startswith('max_'):
                    overall[key] = max(overall[key], value)
                else:
                    overall[key] += value
        same(failures, g['failure'][j*40:j*40+40])
    assert overall['images'] == 192000
    assert overall['packets'] == 655360 and overall['extra_readouts'] == 655360*8
    assert overall['timings'] == overall['pixel_rows'] == 327680*6
    assert overall['new_answers'] == 655360*2 and overall['conditional_answers'] == 655360*16
    assert overall['joint_answers'] == 655360*18
    assert overall['conflict_packets'] == g['gate'][..., :2].sum()
    for a, b in [('packets', 'packets'), ('protected_failures', 'failed'),
                 ('true_eye_paths', 'paths'), ('erased_eye_paths', 'erased')]:
        assert overall[a] == record['all'][b]
    assert abs(overall['max_position']-record['all']['max_error']) < 1.e-10
    dump(HERE/'audit.json', dict(lock=lock, totals=dict(overall), tables=sizes))
    print('JOINT_VERIFIED', overall['packets'], overall['pixel_rows'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    ap.add_argument('--redo', action='store_true')
    args = ap.parse_args()
    verify(args.lock, args.redo)
