"""Audit every validation image and conditional response without importing the 19e pipeline."""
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
from b4519d_check import HEADS, safety, costs, remeasure
from b4519e_replay import trajectory, metric, timing, inspect_block, CLOCKS

HERE = ROOT/'riskshift'
LAWS = 'F0 F1 D0 D1 N0 N1 K0 K1'.split()
EXTRA = {'score', 'wait', 'recover', 'damage', 'spent', 'bins', 'native_miss'}
META = {'seed', 'keep', 'flip', 'common', 'degraded', 'bounds', 'failure'}


def read(name):
    return json.loads((HERE/name).read_bytes())


def replay(j, num, g, guard, base, models, selector, role, grid, params, rule):
    part = slice(j*40, j*40+40)
    law = LAWS[num]
    stats = Counter()
    raw = load(HERE/f'{law}_{j:02d}_raw.npz')
    for key in ['seed', 'keep', 'flip', 'common', 'degraded']:
        same(raw[key], g[key][part])
    same(raw['degraded'], bool(j % 2))
    same(raw['short'], law[1] == '1')
    with patch.object(optics, 'poses', trajectory):
        report = optics.validate(raw, law+('T' if j % 2 else ''), grid)
    stats['images'] += report['prefix_images']+report['expanded_tail_images']
    pixels = risk.symbols([raw])[0]
    photo = remeasure(raw, stats)
    errors, items, extra = [], [], []
    for block, suffix in enumerate(['same', 'cross']):
        out = load(HERE/f'{law}_{j:02d}_{suffix}.npz')
        data = {k:v[part, num, block*2:block*2+2] for k, v in g.items()
                if k not in META and k not in EXTRA}
        old = dict(data, loss=data['loss'][..., :18])
        results = []
        fn = review.labels
        def capture(*args):
            ans = fn(*args)
            results.append(ans)
            return ans
        phase = 'F' if law[0] == 'F' else 'L'
        with patch.object(review, 'labels', capture):
            bad, bundle = prior.one_block(raw, out, block, old, base, models, selector, role,
                                          stats, phase, pixels)
        y, clock, words = bundle
        safety(results, raw, out, y, guard, j, law, block)
        costs(raw, out, block, y, clock, params, photo, data, stats)
        x = metric(raw, out, block, params['Joint'], photo)
        choices = np.column_stack([clock, timing(out, x, rule)])
        extra.append(inspect_block(raw, out, y, choices, stats))
        errors.append(bad)
        items.append((y, choices, words))
    for k in EXTRA:
        same(extra[0][k]+extra[1][k], g[k][part, num])
    prior.pixel_check(items, g['bounds'][part, num], law, stats)
    values = {k:v.item() if isinstance(v, np.generic) else v for k, v in stats.items()}
    return dict(stats=values, failures=np.logical_or.reduce(errors).tolist())


def verify(lock, redo):
    if not __debug__ or digest(HERE/'bound.json') != lock:
        raise ValueError('Explicit published lock required')
    record, rule = read('summary.json'), read('timing.json')
    for name, h in {**read('bound.json'), **rule['files']}.items():
        assert digest(REPO/name) == h, name
    params = json.loads((ROOT/'joint/weights.json').read_bytes())
    g = load(HERE/'groups.npz')
    assert record['lock'] == lock and record['heads'] == HEADS and record['clocks'] == CLOCKS
    assert record['arms'] == prior.TYPES and record['laws'] == LAWS
    for key, value in load(HERE/'design.npz').items():
        same(g[key], value)
    with (HERE/'safety.csv').open(encoding='utf8', newline='') as f:
        entries = list(csv.DictReader(f))
    guard = {(int(r['shard']), r['law'], int(r['block']), r['subset']):r for r in entries}
    assert len(guard) == len(entries) == 128
    models, grid = review.load_models(), check()
    base = json.loads((ROOT/'model.json').read_bytes())
    dual = json.loads((ROOT/'dual/trained.json').read_bytes())
    base['heads'] = [base['reader'], dual['K'], dual['J']]
    selector = json.loads((ROOT/'risk/selector.json').read_bytes())
    role = json.loads((ROOT/'role/trained.json').read_bytes())
    code = {f:digest(REPO/f) for f in ['b4519e_check.py', 'b4519e_replay.py',
                                       'b4519d_check.py', 'b4519d_optics.py', 'b4519d_replay.py',
                                       'b4519c_check.py', 'b4519b_check.py', 'b4519_check.py',
                                       'b4518d_audit.py', 'b4518_optics.py', 'b4518_audit.py']}
    overall = Counter()
    for j in range(4):
        failures = np.zeros(40, bool)
        for num, law in enumerate(LAWS):
            path = HERE/f'audit_{j:02d}_{law}.json'
            seal = dict(lock=lock, groups=digest(HERE/'groups.npz'), shard=j, law=law,
                        guard=digest(HERE/'safety.csv'), auditor=code)
            if redo or not path.exists():
                t = perf_counter()
                info = replay(j, num, g, guard, base, models, selector, role, grid, params, rule)
                dump(path, dict(**seal, **info))
                print('RISK_AUDIT', j, law, round(perf_counter()-t, 2), flush=True)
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
    n = 160*8*512
    assert overall['images'] == 160*8*300
    assert overall['packets'] == 2*n and overall['extra_readouts'] == 2*n*8
    assert overall['timings'] == 6*n and overall['pixel_rows'] == 13*n
    assert overall['shift_timings'] == 7*n and overall['shift_rows'] == n
    assert overall['conditional_selections'] == n*13*27*2
    assert overall['new_answers'] == 2*n*2 and overall['conditional_answers'] == 2*n*16
    assert overall['joint_answers'] == 2*n*18
    assert overall['conflict_packets'] == g['gate'][..., :2].sum()
    for a, b in [('packets', 'packets'), ('protected_failures', 'failed'),
                 ('true_eye_paths', 'paths'), ('erased_eye_paths', 'erased')]:
        assert overall[a] == record['all'][b]
    assert abs(overall['max_position']-record['all']['max_error']) < 1.e-10
    dump(HERE/'audit.json', dict(lock=lock, totals=dict(overall)))
    print('RISK_VERIFIED', overall['packets'], overall['pixel_rows'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    ap.add_argument('--redo', action='store_true')
    args = ap.parse_args()
    verify(args.lock, args.redo)
