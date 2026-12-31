"""Independent B45.19a reconstruction. No imports of its fit, policy or scoring code.

Replay the camera and the eight readouts using the earlier independent audit
path. Reconstruct the new schedules, paired tests and conditional bounds.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
import math
from time import perf_counter
from unittest.mock import patch
import numpy as np

from b4518_core import ROOT, REPO, digest, check, load, same, dump
import b4518d_audit as audit
import b4518_optics as optics

HERE = ROOT/'risk'
LAW = ['F', 'D', 'C', 'FT', 'DT', 'CT']
CLKS = ['014', '034', 'U', 'Phase', 'C', 'V', 'Q', 'Z', 'L', 'Ord', 'Full', 'I']
HEAD = ['G', 'B', 'H', 'K', 'J', 'T', 'T2', 'E']
CASE = np.array(list(np.ndindex((40, 2, 2, 2, 4, 4, 2)))).T
N = CASE.shape[1]


def trajectory(raw, i, law):
    """Compute phase from endpoint distances, including all nine exposure taps."""
    r, angle, sign, first, u, v, mx, my, dx, dy = raw['parameters'][i]
    rate = np.pi/1.864
    assert sign in (-1, 1) and first in (-1, 1)
    assert 2*r >= .14 and rate*r+abs(dx+1j*dy) <= .16 and rate < 1.70
    assert u*(1+.017*1.5/.16) < rate and 6*.017*u/.16**2 < 100*rate
    optics.close([r*rate+abs(dx+1j*dy), 2*r, r*np.hypot(100*rate, rate**2),
                  rate, rate*100], raw['envelope'][i], 1.e-12)
    t = optics.TIME[:, None]+raw['width'][i, :, None]*optics.TICKS
    def rise(x):
        return np.where(x <= 0, 0., np.where(x < .010, 50*x**2, x-.005))

    def motion(left, right):
        return np.where(t <= (left+right)*.5, rise(t-left-.012), right-left-.034-rise(right-t-.012))

    tau = np.clip((-.04-t)/.16, 0., 1.)
    previous = -u*(rise(-.012-t)+.017*tau**2*(3.-2*tau))
    if law[0] == 'F':
        travel = v*rise(t-1.012)
        split = rate*(motion(0., .625)+motion(.625, 1.))
    else:
        before = 1.25 if law[0] == 'D' else rate
        after = (.983*u-(.405-.017)*before)/(.983-.405)
        assert 0 < after < rate and abs(before-after) < rate
        assert not ((t > .400) & (t < .410)).any()
        travel = np.where(t <= .400, before*rise(t-.012), .983*u-after*rise(.988-t))
        split = rate*(motion(1., 1.375)+motion(1.375, 2.))
    optics.close(split[-1], np.pi/2)
    base = mx+1j*my+t*(dx+1j*dy)
    branch = np.array([first, -first])[:, None, None]
    phase = angle+sign*(previous+travel+branch*split)
    arrow = r*np.exp(1j*phase)
    bodies = np.stack([base+arrow, base-arrow], -1)
    z = raw['actual'][i]
    optics.close(z[..., 0]+1j*z[..., 1], bodies[:, :, 4])
    jitter = raw['jitter'][i]
    center = base+(jitter[:, 0]+1j*jitter[:, 1])[:, None]
    rng = np.random.default_rng([451904, int(raw['seed'][i])])
    offset = np.zeros((11, 1))
    increment = rng.choice([-1., 1.], 4)*rng.uniform(.03, .07, 4)
    same(raw['offset'][i], increment)
    offset[[5, 6, 8, 9], 0] = increment
    sent = np.concatenate([arrow, r*np.exp(1j*(phase+offset)), arrow])
    return np.stack([center+sent, center-sent], -1)


def source_ids(raw, case, slots):
    i, r, m, arm, l, h, w = case
    pair, invalid = [], []
    windows = [5, 6, 8, 9]
    for event in (l, h):
        mark = np.zeros((len(i), 9), 'i1')
        chosen = []
        for j, t in enumerate(slots[5:]):
            if t != 10:
                mark[:, j+5] = event == windows.index(t)
            sign = (m != 0) & (raw['flip'][i] == j+1)
            table = raw['link'][i, r, sign.astype(int), :, t-5]
            col = np.arange(len(i))
            base = table[col, w]
            flip = table[col, (w ^ 1)+2*arm]
            chosen.append(np.where(mark[:, j+5], flip, base))
        pair.append(np.column_stack(chosen))
        invalid.append(mark)
    return np.stack(pair, 2), invalid


def schedule(out, selector, stats):
    i, r = CASE[:2]
    anchor = audit.axis(out['prefix'][i, r, 4])
    eyes = audit.axis(out['each'][out['lookup'][0, :, 0]])
    angles = np.angle((eyes/anchor[:, None])**2)*np.sign(out['state'][i, r, 2:3])/2
    audit.gap(angles, out['turn'], stats, 'turn', 1.e-10)
    difference = abs(np.angle((eyes[:, 0]/eyes[:, 1])**2))*.5
    a, b = np.maximum(-angles, 0.).T
    x, y = np.maximum(angles, 0.).T
    features = [(a+b)/2., abs(a-b), .5-.5*np.cos(2*difference), (x+y)/2., abs(x-y)]

    def dot(spec, k):
        z = np.full(len(i), spec['intercept'][k])
        for j, row in enumerate(spec['weight']):
            z += (features[j]-spec['mean'][j])*row[k]/spec['scale'][j]
        return z
    o, h, p, q = (dot(selector[net], k) for net in ('I', 'Full') for k in (0, 1))
    audit.gap(np.column_stack([o, h, p, q]), out['delta'], stats, 'delta', 1.e-9)
    selected = np.column_stack([difference <= np.pi/4, a+b == 0, abs(angles).sum(1) <= 1.,
                                o >= 0, p+q >= 0, o+h >= 0])
    same(selected, out['choice'][:, 6:])
    stats['added_choices'] += selected.size


def all_results(raw, out, spec, models, selector, stats):
    with patch.object(audit, 'source_ids', source_ids):
        ref = audit.inspect(raw, dict(out, choice=out['choice'][:, :6]), spec, models, stats)
    schedule(out, selector, stats)
    i, r, m, arm, l, h, w = CASE
    start = out['prefix'][i, r, 4]
    finish = out['tail'][out['lookup'][0, :, 3]]
    measured = np.stack([start, finish], 1)
    original = raw['actual'][i, w][:, [4, 10]]
    diff = np.square(measured-original).sum((2, 3))-np.square(measured-original[:, :, ::-1]).sum((2, 3))
    assert (diff != 0).all()
    truth = np.logical_xor.reduce(diff > 0, 1)
    assert (truth[::2] != truth[1::2]).all()
    seq = np.arange(N)
    records = {}
    potential = []
    for num, action in enumerate(out['choice'].T):
        idx = seq, action
        query = out['address'][idx]
        report = ((m == 1) & (raw['flip'][i] == query+1)).astype(int)
        error = out['policies'][idx] != truth[:, None, None]
        ok, bad = error[seq, :, report], error[seq, :, 1-report]
        same(ok[:, 4], bad[:, 4])
        loss = 19*ok+bad
        wrong = ok[:, 4].astype(int)
        raw_wrong = out['raw'][idx][:, 4, 0] != truth
        high = 1/(1+np.exp(-np.abs(out['margins'][idx][:, 2]))) >= .95
        mask = out['native'][idx]
        fallback = ~np.isin(mask, [1, 2, 3])
        left = (l == 0) | (l == 3) | (l == 1+action)
        right = (h == 0) | (h == 3) | (h == 1+action)
        values = dict(n=np.ones(N, int), late=action, different_I=action != out['choice'][:, -1],
                      loss=loss, accurate=ok, inaccurate=bad, fallback=fallback,
                      fallback20=loss*fallback[:, None], dual=out['mask'][idx] == 3,
                      fused_excluded=(mask & (1 << truth.astype(int))) == 0,
                      protected_excluded=(out['mask'][idx] & (1 << truth.astype(int))) == 0,
                      left=left, right=right, hits=left & right, query_true=report,
                      high=high, high_wrong=wrong*high, raw_wrong=raw_wrong,
                      raw_high_wrong=high & raw_wrong, changed=wrong != raw_wrong, cost=wrong+wrong*high)
        for k, v in values.items():
            if k not in records:
                records[k] = np.empty((40, 2, 2, 12, *v.shape[1:]), 'i8')
            for z, panel in product(range(2), repeat=2):
                keep = (arm == z) & ((l != h) == panel)
                records[k][:, z, panel, num] = v[keep].reshape(40, -1, *v.shape[1:]).sum(1)
        if num < 2:
            potential.append(np.column_stack([wrong, wrong*high, wrong*(1+high)]))
    same(records['loss'][:, :, :, :6], ref['loss'])
    return records, ref['failure'], truth, np.stack(potential, 1)


def symbols(raws):
    """Intern full, dense camera images, clearing the dictionary after each group."""
    ids = [np.empty_like(raw['counts'], dtype='i4') for raw in raws]
    offsets = [np.r_[0, raw['counts'].ravel().cumsum(dtype='i8')] for raw in raws]
    for i in range(40):
        book = {}
        for raw, code, edges in zip(raws, ids, offsets, strict=True):
            for row in np.unique(raw['link'][i]):
                for eye in (0, 1):
                    b, e = edges[2*row+eye:2*row+eye+2]
                    dense = np.zeros(19200, 'u1')
                    dense[raw['index'][b:e]] = raw['pixels'][b:e]
                    code[row, eye] = book.setdefault(dense.tobytes(), len(book))
    return ids


def independent_bounds(early, late, stats):
    # early/late is a physical branch label here, not the chosen clock.
    two = [early, late]
    labels = symbols([x[0] for x in two])
    words = []
    for (raw, out, _, _), letter in zip(two, labels, strict=True):
        now = []
        for order in audit.SCHEDULES:
            source = source_ids(raw, CASE, order)[0]
            now.append(letter[source, [0, 1]].reshape(N, 8))
        words.append(np.stack(now, 1))
    # Count exact positive-world matches, including both shutter orders.
    for i in range(40):
        slot = int(early[0]['parameters'][i, 3] < 0)
        f = labels[0][early[0]['link'][i, :, :, slot, 0], :]
        g = labels[1][late[0]['link'][i, :, :, 0, 0], :]
        stats['sixth_side_matches'] += int((f == g).sum())
        stats['sixth_side_comparisons'] += f.size
    word = np.concatenate(words)
    choice = np.concatenate([o['choice'] for _, o, _, _ in two])
    label = np.concatenate([y for _, _, y, _ in two]).astype(int)
    loss = np.concatenate([v for _, _, _, v in two])
    i, r, m, a = np.tile(CASE[:4], (1, 2))
    g = 2*i+a
    cell = 4*g+2*r+m
    branch = np.arange(2*N)//N
    count = dict(prefix_floor=np.zeros((80, 3), 'i8'), known_branch_floor=np.zeros((80, 3), 'i8'))
    for k in ('prefixes', 'joint_prefix', 'joint_rows'):
        count[k] = np.zeros(80, 'i8')
    for k in ('lower', 'ambiguous', 'tied', 'histories', 'conflicts'):
        count[k] = np.zeros((80, 12), 'i8')
    for k in ('tie', 'skew', 'pure'):
        count[k] = np.zeros((80, 12, 3), 'i8')
    def indices(lines):
        table = {}
        return np.fromiter((table.setdefault(row, len(table)) for row in lines), dtype=int, count=2*N)
    first = indices(zip(cell, word[:, 0, 0], word[:, 0, 1], strict=True))
    seen = np.bincount(first*2+branch, minlength=2*(first.max()+1)).reshape(-1, 2)
    sums = np.zeros((*seen.shape, 2, 3), 'i8')
    np.add.at(sums, (first, branch), loss)
    parent = np.zeros(len(seen), int)
    parent[first] = g
    shared = (seen > 0).all(1)
    for k, value in [('prefix_floor', sums.sum(1).min(1)),
                     ('known_branch_floor', sums.min(2).sum(1)),
                     ('prefixes', np.ones(len(seen), int)), ('joint_prefix', shared),
                     ('joint_rows', shared*seen.sum(1))]:
        np.add.at(count[k], parent, value)
    for k, clock in enumerate(choice.T):
        data = word[np.arange(2*N), clock]
        ids = indices(zip(cell, clock, *data.T, strict=True))
        cnt = np.zeros((ids.max()+1, 2), 'i8')
        np.add.at(cnt, (ids, label), 1)
        home = np.zeros(len(cnt), int)
        home[ids] = g
        mixed = (cnt > 0).all(1)
        tie = cnt[:, 0] == cnt[:, 1]
        for key, value in [('lower', cnt.min(1)), ('ambiguous', mixed*cnt.sum(1)),
                           ('tied', tie*cnt.sum(1)), ('histories', np.ones(len(cnt), int)),
                           ('conflicts', mixed)]:
            np.add.at(count[key][:, k], home, value)
        realized = loss[np.arange(2*N), clock]
        for key, flag in [('tie', tie), ('skew', mixed & ~tie), ('pure', ~mixed)]:
            np.add.at(count[key][:, k], g, realized*flag[ids, None])
    return {k:v.reshape(40, 2, *v.shape[1:]) for k, v in count.items()}


def read(name):
    with (HERE/(name+'.csv')).open('r', encoding='utf-8', newline='') as rows:
        return list(csv.DictReader(rows))


def tables(group, summary):
    # Re-index by group with boolean selection, independent of the scoring loops.
    released = group['keep']
    assert released.sum() == 180
    def get(k, trial, panel, c):
        a = 'XY'.index(trial[1])
        z = 'DC'.index(trial[0])
        col = CLKS.index(c)
        use = np.array([name[0] in ('F', trial[0]) for name in LAW])
        both = group[k][released][:, :, a, :, col][:, use]
        assert both.shape[:3] == (180, 4, 2)
        v = both.sum(1)
        return v.sum(1) if panel == 'All' else v[:, 'SA'.index(panel)]

    def lookup(name, fields, size):
        source = read(name)
        table = {tuple(row[k] for k in fields.split()):row for row in source}
        assert len(source) == len(table) == size
        return table

    results = lookup('results', 'trial panel clock reader', 1152)
    risks = lookup('risk', 'trial panel clock', 144)
    limits = lookup('limits', 'trial clock', 48)
    losses = {}
    for trial, panel, c in product(('DX', 'DY', 'CX', 'CY'), ['S', 'A', 'All'], CLKS):
        key = trial, panel, c
        total = get('loss', *key)
        assert (total == 19*get('accurate', *key)+get('inaccurate', *key)).all()
        n = int(get('n', *key).sum())
        assert n == {'S':23040, 'A':69120, 'All':92160}[panel]
        for h, head in enumerate(HEAD):
            row = results[(*key, head)]
            value = int(total[:, h].sum())
            assert int(row['expected20']) == value
            assert int(row['n']) == n and float(row['error_pct']) == value*5/n
            for field, col in [('accurate', 'correct_report'), ('inaccurate', 'bad_report'),
                               ('fallback20', 'fallback20')]:
                assert int(row[col]) == get(field, *key)[:, h].sum()
            for field in ('late', 'different_I', 'left', 'right', 'hits', 'query_true', 'dual',
                          'fallback', 'fused_excluded', 'protected_excluded', 'failed'):
                assert int(row[field]) == get(field, *key).sum()
        v = risks[key]
        assert v['reader'] == 'J' and int(v['wrong'])*20 == total[:, 4].sum()
        for field in ('n', 'late', 'different_I', 'high', 'high_wrong', 'raw_wrong',
                      'raw_high_wrong', 'changed', 'cost'):
            assert int(v[field]) == get(field, *key).sum()
        if panel == 'All':
            z, a = 'DC'.index(trial[0]), 'XY'.index(trial[1])
            row = limits[(trial, c)]
            for field in ('lower', 'ambiguous', 'tied', 'histories', 'conflicts', 'prefixes',
                          'joint_prefix', 'joint_rows', 'prefix_floor', 'known_branch_floor',
                          'tie', 'skew', 'pure'):
                values = group[field][released, z, a]
                if field not in ('prefixes', 'joint_prefix', 'joint_rows', 'prefix_floor',
                                 'known_branch_floor'):
                    values = values[:, CLKS.index(c)]
                if values.ndim == 1:
                    assert int(row[field]) == values.sum()
                else:
                    for j, m in enumerate(('wrong', 'high_wrong', 'cost')):
                        assert int(row[field+'_'+m]) == values[:, j].sum()
            for h, who in enumerate(HEAD):
                losses[(trial, c, who, 'wrong')] = total[:, h]
            for name in ('high_wrong', 'cost'):
                losses[(trial, c, 'J', name)] = get(name, *key)*20

    tests = read('contrasts')
    passed = []
    controls = [('Q', 'J'), ('Phase', 'J'), ('Z', 'J'), ('L', 'J'), ('Full', 'J'), ('Ord', 'J')]
    planned = [(c, h, e) for c, h in controls for e in ('wrong', 'high_wrong', 'cost')]
    planned.extend((c, h, 'wrong') for c, h in [('I', 'G'), ('I', 'B'), ('I', 'E'), ('I', 'H'),
                                                ('Phase', 'G'), ('Phase', 'B'), ('Q', 'E')])
    assert len(tests) == 100
    for j, row in enumerate(tests):
        trial = ('DX', 'DY', 'CX', 'CY')[j//25]
        c, h, metric = planned[j % 25]
        assert (row['trial'], row['reference'], row['against'], row['metric']) == (trial, c, h, metric)
        assert row['clock'] == 'I' and row['reader'] == 'J' and int(row['index']) == j
        x = losses[(trial, c, h, metric)]-losses[(trial, 'I', 'J', metric)]
        assert sha256(x.astype('<i4').tobytes()).hexdigest() == row['paired']
        wins = sum(int(t > 0) for t in x)
        losses_n = sum(int(t < 0) for t in x)
        effective = wins+losses_n
        assert [int(row[k]) for k in ('wins', 'losses', 'ties')] == [wins, losses_n, 180-effective]
        threshold = abs(wins-losses_n)
        p = sum(math.comb(effective, k) for k in range(effective+1)
                if abs(2*k-effective) >= threshold)/2**effective
        assert float(row['p']) == p
        gen = np.random.Generator(np.random.PCG64([451919, j]))
        sums = []
        for _ in range(20):
            idx = gen.integers(180, size=(1000, 180))+180*np.arange(1000)[:, None]
            multiplicity = np.bincount(idx.ravel(), minlength=180000).reshape(-1, 180)
            sums.append(multiplicity@x)
        ordered = np.sort(np.concatenate(sums))
        assert sha256(ordered.astype('<i4').tobytes()).hexdigest() == row['draws']
        lo, hi, net = int(ordered[499]), int(ordered[-501]), int(x.sum())
        assert int(row['denominator20']) == 1843200
        for tag, field, value in [('lower20', 'lower_pp', lo), ('upper20', 'upper_pp', hi),
                                  ('net20', 'gain_pp', net)]:
            assert int(row[tag]) == value and float(row[field]) == value*5/92160
        better = p < .0005 and wins > losses_n and net > 0 and lo > 0
        worse = p < .0005 and wins < losses_n and net < 0 and hi < 0
        assert row['verdict'] == ('better' if better else 'worse' if worse else 'unresolved')
        if j in (75, 76, 78, 79):
            assert row['verdict'] == summary['principal_checks'][c+'_'+metric]
            passed.append(better)
    assert len(passed) == 4 and summary['success'] == (all(passed) and summary['all']['failed'] == 0)


def replay(lock, redo):
    assert __debug__ and digest(HERE/'bound.json') == lock
    for file, expected in json.loads((HERE/'bound.json').read_bytes()).items():
        assert digest(REPO/file) == expected
    config = load(HERE/'design.npz')
    seen = load(HERE/'groups.npz')
    for k in config:
        same(config[k], seen[k])
    for b in range(10):
        mark = slice(20*b, 20*b+20)
        seeds = 1480200000+100*b+np.random.default_rng([451801, 9, b]).permutation(20)
        same(seeds, seen['seed'][mark])
        same(np.random.default_rng([451802, 9, b]).permutation(20) < 18, seen['keep'][mark])
    summary = json.loads((HERE/'summary.json').read_bytes())
    assert summary['lock'] == lock and summary['clocks'] == CLKS and summary['readers'] == HEAD
    assert summary['laws'] == LAW and summary['arms'] == 'XY' and summary['panels'] == 'SA'
    tables(seen, summary)
    print('RISK_TABLES', 1152, 144, 48, 100, flush=True)
    models, grid = audit.load_models(), check()
    spec = json.loads((ROOT/'model.json').read_bytes())
    trained = json.loads((ROOT/'dual/trained.json').read_bytes())
    spec['heads'] = [spec['reader'], trained['K'], trained['J']]
    selector = json.loads((HERE/'selector.json').read_bytes())
    roll = Counter()
    for j in range(5):
        target = HERE/f'audit_{j:02d}.json'
        seal = dict(lock=lock, auditor=digest(REPO/'b4519_check.py'),
                    groups=digest(HERE/'groups.npz'), shard=j)
        if redo or not target.exists():
            part, stats = slice(40*j, 40*j+40), Counter()
            started = perf_counter()
            issues = []
            limits = [Counter(), Counter()]
            for tag in ('', 'T'):
                checked = []
                for kind in 'FDC':
                    law = kind+tag
                    raw, out = (load(HERE/f'{law}_{j:02d}_{k}.npz') for k in ['raw', 'out'])
                    for k in config:
                        same(raw[k], config[k][part])
                    with patch.object(optics, 'poses', trajectory):
                        test = optics.validate(raw, law, grid)
                    stats['optical_checks'] += test['prefix_images']+test['expanded_tail_images']
                    score, failure, truth, loss = all_results(raw, out, spec, models, selector, stats)
                    for k, v in score.items():
                        same(v, seen[k][part, LAW.index(law)])
                    issues.append(failure)
                    checked.append((raw, out, truth, loss))
                    print('RISK_REPLAY', j, law, round(perf_counter()-started, 1), flush=True)
                for z in (0, 1):
                    totals = Counter()
                    terms = independent_bounds(checked[0], checked[1+z], totals)
                    for k, v in terms.items():
                        limits[z][k] += v
                    for k, v in totals.items():
                        stats['DC'[z]+'_'+k] += v
            same(np.logical_or.reduce(issues), seen['failure'][part])
            for z, acc in enumerate(limits):
                for k, v in acc.items():
                    same(v, seen[k][part, z])
            dump(target, dict(**seal, stats={k:v.item() if isinstance(v, np.generic) else v
                                            for k, v in stats.items()}))
        result = json.loads(target.read_bytes())
        values = result.pop('stats')
        assert result == seal
        for k, v in values.items():
            if k.startswith('max_'):
                roll[k] = max(roll[k], v)
            else:
                roll[k] += v
    for k, ref in [('packets', 'packets'), ('protected_failures', 'failed'),
                   ('true_eye_paths', 'paths'), ('erased_eye_paths', 'erased')]:
        assert roll[k] == summary['all'][ref]
    assert abs(roll['max_position']-summary['all']['max_error']) < 1.e-10
    assert roll['packets'] == 614400 and roll['conditional_answers'] == 614400*16
    assert roll['clock_decisions'] == roll['added_choices'] == 307200*6
    assert roll['optical_checks'] == 360000
    dump(HERE/'audit.json', dict(lock=lock, totals=dict(roll), results=1152, risk=144,
                                 limits=48, comparisons=100))
    print('RISK_VERIFIED', roll['packets'], roll['protected_failures'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    ap.add_argument('--redo', action='store_true')
    args = ap.parse_args()
    replay(args.lock, args.redo)
