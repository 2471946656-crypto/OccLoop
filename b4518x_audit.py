"""Reconstruct X exposures, decisions and the exact hidden-fault partitions."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np

import b4518d_audit as audit
from b4518_core import ROOT, REPO, check, digest, load, dump, same
from b4518_optics import validate
from b4518p_check import motion

HERE = ROOT/'exchange'
DIM = (40, 2, 2, 1, 4, 4, 2)
NAMES = ['014', '034', 'U', 'Phase', 'C', 'V', 'Q']
READ = ['G', 'B', 'H', 'K', 'J', 'T', 'T2', 'E']


def source_ids(raw, case, slots):
    i, r, m, arm, l, h, w = case
    assert not arm.any()
    pair, invalid = [], []
    windows = [5, 6, 8, 9]
    for event in (l, h):
        mark = np.zeros((len(i), 9), 'i1')
        chosen = []
        for j, t in enumerate(slots[5:]):
            if t != 10:
                mark[:, j+5] = event == windows.index(t)
            sign = (m != 0) & (raw['flip'][i] == j+1)
            clean0 = raw['link'][i, r, sign.astype(int), w, t-5]
            clean1 = raw['link'][i, r, sign.astype(int), 1-w, t-5]
            chosen.append(np.where(mark[:, j+5], clean1, clean0))
        pair.append(np.column_stack(chosen))
        invalid.append(mark)
    return np.stack(pair, 2), invalid


def alphabet(raw, law):
    """Verify which pictures of a single eye distinguish the two worlds.

    Check the clean sources at every time and both reversal polarities. Within
    one cell, slot and ordinal, binary symbols then encode the exact pixels.
    """
    offset = np.r_[0, raw['counts'].ravel().cumsum(dtype='i8')]
    ids = []
    for b, e in zip(offset[:-1], offset[1:], strict=True):
        image = np.zeros(19200, 'u1')
        image[raw['index'][b:e]] = raw['pixels'][b:e]
        ids.append(image.tobytes())
    classes = {}
    code = np.array([classes.setdefault(x, len(classes)) for x in ids]).reshape(-1, 2)
    images = code[raw['link'][:, :, :, :2]]
    distinct = images[:, :, :, 0] != images[:, :, :, 1]
    expected = np.zeros_like(distinct)
    expected[..., [0, 1] if law[0] == 'F' else [3, 4], :] = True
    same(distinct, expected)
    return distinct.size


def histogram(packet, cell, label, which, num=160):
    """Exact error floor from a direct histogram, with no policy input."""
    key = 256*cell+packet
    hist = np.bincount((2*key+label)[which], minlength=2*num*256).reshape(num, 256, 2)
    mixed = (hist > 0).all(-1)
    return dict(lower=np.minimum(hist[:, :, 0], hist[:, :, 1]).sum(1),
                ambiguous=(hist.sum(2)*mixed).sum(1), conflicts=mixed.sum(1),
                classes=(hist.sum(2) > 0).sum(1))


def verify_block(raw, out, law, spec, models, stats):
    stats['single_eye_comparisons'] += alphabet(raw, law)
    # The old independent validator expects two arms and six clocks. Only
    # its arm zero is populated here. Q is replayed independently below.
    six = dict(out, choice=out['choice'][:, :6])
    with patch.object(audit, 'DIM', DIM), patch.object(audit, 'source_ids', source_ids):
        earlier = audit.inspect(raw, six, spec, models, stats)
    i, r, m, _, l, h, w = np.indices(DIM).reshape(7, -1)
    panel = l != h
    cell = (i*2+r)*2+m
    x = out['each'][out['lookup'][0, :, 0]]
    z = audit.axis(x)
    angle = .5*np.angle((z[:, 0]/z[:, 1])**2)
    gap = abs(angle)
    same(gap <= np.pi/4, out['choice'][:, 6])
    audit.gap(np.sin(angle)**2, out['discrepancy'], stats, 'q', 1.e-12)
    stats['q_decisions'] += len(i)
    stats['max_acute_when_late'] = max(stats['max_acute_when_late'],
                                      float(gap[gap <= np.pi/4].max(initial=0.)))
    stats['max_complement_when_early'] = max(stats['max_complement_when_early'],
                                float((np.pi/2-gap[gap > np.pi/4]).max(initial=0.)))
    early = law.startswith('F')
    def word(times):
        # The symbol carries the apparent world at each camera and tick.
        bits = np.zeros(len(w), int)
        for tick in times:
            for event in (l, h):
                show = (tick < 2) == early
                bit = (w != (event == tick)) & show
                bits = 2*bits+bit
        return bits
    fixed = word((0, 1, 2, 3))
    first, second = word((0, 1, 3)), 64+word((0, 2, 3))
    data = {name:np.zeros((40, 2, 7), 'i4') for name in
            ('lower', 'classes', 'conflicts', 'ambiguous', 'twins', 'n', 'late')}
    data['loss'] = np.zeros((40, 2, 7, 8), 'i4')
    for k in ['raw_wrong', 'high', 'high_wrong', 'high_ambiguous', 'high_ambiguous_wrong']:
        data[k] = np.zeros((40, 2, 7, 3), 'i4')
    data['failure'] = earlier['failure']
    y0 = out['prefix'][i, r, 4]
    y1 = out['tail'][out['lookup'][0, :, 3]]
    u = np.stack([y0, y1], 1)
    v = raw['actual'][i, w][:, [4, 10]]
    delta = np.square(u-v).sum((2, 3))-np.square(u-v[:, :, ::-1]).sum((2, 3))
    assert (delta != 0).all()
    truth = np.logical_xor.reduce(delta > 0, 1)
    assert (truth[::2] != truth[1::2]).all()
    for p in (0, 1):
        full = histogram(fixed, cell, w, panel == p)
        assert (full['lower'] == 2).all()
        stats['all_windows_cells'] += len(full['lower'])
    for c, action in enumerate(out['choice'].T):
        symbol = np.where(action == 0, first, second)
        selected = np.arange(len(i)), action
        query = out['address'][selected]
        status = ((m == 1) & (raw['flip'][i] == query+1)).astype(int)
        pred = out['policies'][selected]
        misses = (pred != truth[:, None, None]).astype(int)
        error = 19*misses[np.arange(len(i)), :, status]+misses[np.arange(len(i)), :, 1-status]
        for p in (0, 1):
            include = panel == p
            info = histogram(symbol, cell, w, include)
            above = abs(out['margins'][selected][include]) >= np.log(19.)
            missed = out['raw'][selected][include, 2:5, 0] != truth[include, None]
            klass = cell[include]*256+symbol[include]
            left_class, right_class = (np.unique(klass[w[include] == side]) for side in (0, 1))
            hidden = np.isin(klass, np.intersect1d(left_class, right_class))[:, None]
            for name, mark in [('high', above), ('raw_wrong', missed), ('high_wrong', above & missed),
                               ('high_ambiguous', above & hidden),
                               ('high_ambiguous_wrong', above & missed & hidden)]:
                data[name][:, p, c] = mark.reshape(40, -1, 3).sum(1)
            for field, value in info.items():
                data[field][:, p, c] = value.reshape(40, 4).sum(1)
            data['n'][:, p, c] = include.reshape(40, -1).sum(1)
            data['late'][:, p, c] = action[include].reshape(40, -1).sum(1)
            paired = (symbol[::2] == symbol[1::2])[include[::2]]
            data['twins'][:, p, c] = paired.reshape(40, -1).sum(1)
            data['loss'][:, p, c] = error[include].reshape(40, -1, 8).sum(1)
            if p == 0 or c in (0, 1, 6):
                # Test the prespecified expressions; keep any failures visible.
                expect = 2 if not p or c == 6 or (c == 0) == early else 6
                stats['formula_checks'] += len(info['lower'])
                stats['formula_failures'] += int((info['lower'] != expect).sum())
            assert (info['lower'] >= 2).all()
            assert (error[include].reshape(160, -1, 8).sum(1) >= 20*info['lower'][:, None]).all()
    for key in ('twins', 'loss'):
        same(data[key][:, :, :6], earlier[key][:, 0])
    return data


def tables(group, summary):
    def read(name):
        with (HERE/name).open(encoding='utf8', newline='') as file:
            return list(csv.DictReader(file))
    needed = set(product('SA', NAMES, READ))
    for row in read('results.csv'):
        p, c, method = row['panel'], row['clock'], row['reader']
        needed.remove((p, c, method))
        index = group['keep'], 'SA'.index(p), NAMES.index(c)
        t = {k:v[index].sum(0) for k, v in group.items() if v.ndim >= 3}
        n, count = int(t['n']), int(t['lower'])
        assert n == {'S':46080, 'A':138240}[p]
        for key in ('n', 'lower', 'twins', 'ambiguous', 'late', 'classes', 'conflicts',
                    'left', 'right', 'dual', 'fused_excluded', 'protected_excluded', 'fallback', 'failed'):
            assert int(row[key]) == t[key]
        loss = int(t['loss'][READ.index(method)])
        assert loss == int(row['expected20']) == int(row['extra20'])+20*count
        assert abs(float(row['error_pct'])-5*loss/n) < 1.e-11
        assert abs(float(row['lower_pct'])-100*count/n) < 1.e-11
    assert not needed
    needed = set(product('SA', NAMES, 'HKJ'))
    for record in read('confidence.csv'):
        tag, clock, name = record['panel'], record['clock'], record['reader']
        needed.remove((tag, clock, name))
        ix = group['keep'], 'SA'.index(tag), NAMES.index(clock)
        for k in ('n', 'ambiguous', 'raw_wrong', 'high', 'high_wrong', 'high_ambiguous', 'high_ambiguous_wrong'):
            addr = ix if k in ('n', 'ambiguous') else ix+('HKJ'.index(name),)
            assert int(record[k]) == group[k][addr].sum()
        assert int(record['high_ambiguous_wrong']) <= int(record['high_wrong']) <= int(record['high'])
    assert not needed
    tests = read('contrasts.csv')
    assert len(tests) == 22
    for j, row in enumerate(tests):
        p = j//11
        assert row['panel'] == 'SA'[p] and row['clock'] == 'Q' and int(row['index']) == j
        control = ['U', 'Phase', 'U', 'Phase', 'Q', 'Q', 'Q', 'Q', 'Q', 'Phase', 'Phase'][j % 11]
        reader = ['-', '-', 'J', 'J', 'K', 'H', 'E', 'G', 'B', 'G', 'B'][j % 11]
        head = '-' if reader == '-' else 'J'
        assert [row['reference'], row['against'], row['reader']] == [control, reader, head]
        def num(c, r):
            v = group['keep'], p, NAMES.index(c)
            return group['lower'][v] if head == '-' else group['loss'][v+(READ.index(r),)]
        delta = num(control, reader)-num('Q', head)
        scale = [46080, 138240][p]*(1 if head == '-' else 20)
        assert int(row['denominator']) == scale
        a, b = int((delta > 0).sum()), int((delta < 0).sum())
        assert (a, b, 360-a-b) == tuple(int(row[k]) for k in ('wins', 'losses', 'ties'))
        part = total = 1
        for z in range(1, min(a, b)+1):
            part = part*(a+b+1-z)//z
            total += part
        prob = min(1., 2*total/(1 << (a+b)))
        assert prob == float(row['p'])
        rng = np.random.PCG64([451818, 58+j])
        draws = []
        for _ in range(100):
            raw = rng.random_raw(72000)
            assert int(raw.min()) >= 2**64 % 360
            which = (raw % 360).astype(int)+360*np.repeat(np.arange(200), 360)
            frequency = np.bincount(which, minlength=72000).reshape(200, 360)
            draws.extend((frequency@delta).tolist())
        draws.sort()
        assert row['paired'] == sha256(delta.astype('<i4').tobytes()).hexdigest()
        assert row['draws'] == sha256(np.asarray(draws, '<i4').tobytes()).hexdigest()
        for name, key, value in [('net', 'gain_pp', int(delta.sum())),
                                 ('lower', 'lower_pp', draws[499]), ('upper', 'upper_pp', draws[19499])]:
            assert value == int(row[name]) and abs(float(row[key])-100*value/scale) < 1.e-12
        label = 'unresolved'
        if prob < .05/22:
            if a > b and delta.sum() > 0 and draws[499] > 0:
                label = 'better'
            if b > a and delta.sum() < 0 and draws[19499] < 0:
                label = 'worse'
        assert label == row['verdict']
    for name, mask in [('all', np.ones(400, bool)), ('released', group['keep'])]:
        totals = summary[name]
        assert totals['failing_groups'] == int(group['failure'][mask].sum())
        assert totals['groups'] == int(mask.sum())
        if not totals['failing_groups']:
            assert abs((1-totals['upper95_if_zero'])**totals['groups']-.05) < 1.e-12
        entries = [v for v in read('safety.csv') if v['subset'] == name]
        assert len(entries) == 40
        for k in ('packets', 'paths', 'excluded', 'erased', 'outside', 'alarm', 'invalid', 'failed'):
            assert sum(int(t[k]) for t in entries) == totals[k]


def main(lock, redo):
    assert __debug__ and digest(HERE/'bound.json') == lock
    for file, h in json.loads((HERE/'bound.json').read_bytes()).items():
        assert digest(REPO/file) == h
    design = load(HERE/'design.npz')
    group = load(HERE/'groups.npz')
    for k in design:
        same(design[k], group[k])
    for b in range(20):
        sl = slice(20*b, 20*b+20)
        for tag in (451801, 451802):
            u = np.random.default_rng([tag, 7, b]).permutation(20)
            if tag == 451801:
                same(group['seed'][sl], 1478800000+100*b+u)
            else:
                same(group['keep'][sl], u < 18)
    for seed, ordinal in zip(design['seed'], design['flip'], strict=True):
        assert np.random.default_rng([451803, seed]).integers(1, 5) == ordinal
    summary = json.loads((HERE/'summary.json').read_bytes())
    assert summary['lock'] == lock and summary['clocks'] == NAMES and summary['readers'] == READ
    tables(group, summary)
    print('EXCHANGE_TABLES', 112, 22, flush=True)
    grid, models = check(), audit.load_models()
    spec = json.loads((ROOT/'model.json').read_bytes())
    trained = json.loads((ROOT/'dual/trained.json').read_bytes())
    spec['heads'] = [spec['reader'], trained['K'], trained['J']]
    roll = Counter()
    for j in range(10):
        dest = HERE/f'audit_{j:02d}.json'
        seal = dict(lock=lock, program=digest(REPO/'b4518x_audit.py'),
                    groups=digest(HERE/'groups.npz'), shard=j)
        if redo or not dest.exists():
            stats, values = Counter(), []
            part = slice(40*j, 40*j+40)
            then = perf_counter()
            for suffix in ['', 'T']:
                f, d = (load(HERE/f'{kind}{suffix}_{j:02d}_raw.npz') for kind in 'FD')
                motion(f, d, suffix)
                for kind, raw in [('F', f), ('D', d)]:
                    for k in design:
                        same(raw[k], design[k][part])
                    law = kind+suffix
                    count = validate(raw, law, grid)
                    stats['optical_checks'] += count['prefix_images']+count['expanded_tail_images']
                    if kind == 'D':
                        raw['entry'] = raw.pop('stop')
                        stats['paused_entry_images'] += 160
                    out = load(HERE/f'{law}_{j:02d}_out.npz')
                    values.append(verify_block(raw, out, law, spec, models, stats))
                    print('EXCHANGE_REPLAY', j, law, round(perf_counter()-then, 2), flush=True)
            for name in values[0]:
                cols = np.stack([item[name] for item in values])
                value = cols.any(0) if name == 'failure' else cols.sum(0)
                same(value, group[name][part])
            dump(dest, dict(**seal, stats={k:v.item() if isinstance(v, np.generic) else v
                                          for k, v in stats.items()}))
        test = json.loads(dest.read_bytes())
        metrics = test.pop('stats')
        assert test == seal
        for k, value in metrics.items():
            if k.startswith('max_'):
                roll[k] = max(roll[k], value)
            else:
                roll[k] += value
    for key, column in [('protected_failures', 'failed'), ('true_eye_paths', 'paths'),
                        ('erased_eye_paths', 'erased'), ('packets', 'packets')]:
        assert roll[key] == summary['all'][column]
    assert abs(roll['max_position']-summary['all']['max_error']) < 1.e-10
    assert roll['packets'] == 409600 and roll['conditional_answers'] == 409600*16
    assert roll['q_decisions']+roll['clock_decisions'] == 204800*7
    assert roll['all_windows_cells'] == 12800
    dump(HERE/'audit.json', dict(lock=lock, totals=dict(roll), results=112, comparisons=22))
    print('EXCHANGE_VERIFIED', roll['packets'], roll['formula_failures'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    ap.add_argument('--redo', action='store_true')
    args = ap.parse_args()
    main(args.lock, args.redo)
