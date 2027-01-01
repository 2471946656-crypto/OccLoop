"""Reconstruct B45.19b from the sealed image bank without the new model or scorer."""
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
from b4519_check import all_results, CASE, symbols, source_ids
from b4519_template import cross_check

HERE = ROOT/'role'
LAW = ['F', 'L', 'R', 'FT', 'LT', 'RT']
HEAD = ['G', 'B', 'H', 'K', 'J', 'T', 'T2', 'E', 'E6', 'M6', 'V', 'Vote',
        'Plain', 'Flat', 'Drop', 'Rnet']
I, R, MODE, ARM, LEFT, RIGHT, WORLD = CASE
ROW = np.arange(len(I))
RATE = np.pi/1.864


def rise(s):
    return np.where(s <= 0., 0., np.where(s < .010, 50*s**2, s-.005))


def phases(t, code, u, v):
    # Back-integrate from the known final angle, outside of the acceleration band.
    def between(left, right):
        return np.where(t <= .5*(left+right), rise(t-left-.012),
                        right-left-.034-rise(right-t-.012))
    start = 0. if code == 'F' else 1.
    split = RATE*(between(start, start+.5)+between(start+.5, start+1))
    if code == 'F':
        front = .3*v
        back = (.983*v-(1.405-1.017)*front)/(2.-1.405)
        assert ((t <= 1.4) | (t >= 1.41)).all()
        drift = np.where(t <= 1.4, front*rise(t-1.012), .983*v-back*(2.-t))
    else:
        front = .686+.12*u if code == 'L' else 1.4575+.15*u
        back = (.983*u-(.472-.017)*front)/(.983-.472)
        assert ((t <= .467) | (t >= .477)).all()
        drift = np.where(t <= .467, front*rise(t-.012), .983*u-back*rise(.988-t))
    assert np.all((front > 0.) & (back > 0.) & (front < RATE) & (back < RATE))
    return drift, split


def trajectory(raw, i, law):
    radius, phi, orient, branch, u, v, x, y, dx, dy = raw['parameters'][i]
    assert u*(1+.017*1.5/.16) < RATE and 6*.017*u/.16**2 < 100*RATE
    assert 2*radius >= .14 and RATE*radius+abs(dx+1j*dy) <= .16
    optics.close([radius*RATE+abs(dx+1j*dy), 2*radius, radius*np.hypot(100*RATE, RATE**2),
                  RATE, 100*RATE], raw['envelope'][i], 1.e-12)
    t = optics.TIME[:, None]+raw['width'][i, :, None]*optics.TICKS
    d = np.clip((-.04-t)/.16, 0., 1.)
    history = -u*(rise(-.012-t)+.017*d*d*(3.-2*d))
    shared, split = phases(t, law[0], u, v)
    optics.close(split[-1], np.pi/2)
    angle = phi+orient*(history+shared+np.array([branch, -branch])[:, None, None]*split)
    center = x+1j*y+t*(dx+1j*dy)
    arrow = radius*np.exp(1j*angle)
    actual = np.stack([center+arrow, center-arrow], -1)
    a = raw['actual'][i]
    optics.close(a[..., 0]+1j*a[..., 1], actual[:, :, 4])
    delta = np.zeros((11, 1))
    rng = np.random.default_rng([451905, int(raw['seed'][i])])
    delta[[5, 6, 8, 9], 0] = rng.choice([-1., 1.], 4)*rng.uniform(.018, .092, 4)
    same(delta[[5, 6, 8, 9], 0], raw['offset'][i])
    pts = np.concatenate([arrow, arrow*np.exp(1j*delta), arrow])
    center = center+(raw['jitter'][i, :, 0]+1j*raw['jitter'][i, :, 1])[:, None]
    return np.stack([center+pts, center-pts], -1)


def matched(s, start, finish, eyes, late, mask):
    base = audit.axis(start)
    end = audit.axis(finish)/base
    mag = (np.angle(end**2)*np.sign(s)/2+np.pi/2)/.983
    measured = (audit.axis(eyes)/base[:, None, None])**2
    t = np.array([.375, 1.25 if late else .75, 1.625])[None]
    costs = []
    for letter in 'FLR':
        shared, split = phases(t, letter, mag[:, None].clip(.8, 1.1), mag[:, None].clip(.65, 1.05))
        for z in (shared+split, shared-split):
            angle = np.angle(measured*np.exp(-2j*np.sign(s)[:, None]*z)[:, :, None])
            costs.append(np.log(1.+625*angle**2).sum((1, 2)))
    scores = np.array(costs)
    chosen = np.argmax(scores <= scores.min(0)+1.e-12, 0)
    return np.where(mask == 3, (chosen % 2 == 0) ^ (end.real < 0.), mask == 2)


def reconstruct(s, start, finish, eyes, late, mask, spec):
    f, g = audit.axis(start), audit.axis(finish)
    images = audit.axis(eyes)
    def relative(x, y):
        return np.sign(s)[:, None]*np.angle((x/y)**2)/2
    a = relative(images[:, 0], f[:, None])
    b = relative(g[:, None], images[:, 1]) if late else relative(images[:, 1], f[:, None])
    e = relative(g[:, None], images[:, 2])
    value = np.abs(b).sum(1)*.5
    rev = (value >= spec['thresholds'][int(late)]) == late
    fixed = (value >= 1.) == late

    def head(r, kind, omit=False):
        features = np.zeros((len(I), 10))
        for j in (0, 1):
            first = np.where(r, e[:, j], 0. if omit else a[:, j])
            last = b[:, j]
            n = np.sign(first)
            t = np.sign(last)*(r == late)
            u = .0004/(.0004+(abs(first)-spec['location'][0])**2)
            v = .0004*(r == late)/(.0004+(abs(last)-spec['location'][1])**2)
            features += np.column_stack([n, n*u, n*u*u, t, t*v, t*v*v, n*v, t*u, n*u*v, t*u*v])
        w = spec[kind]
        x = np.zeros(len(r))
        for col, scale in zip(np.array(w['hidden']).T, w['weight'], strict=True):
            x += scale*np.tanh((features*col).sum(1)/2)
        return x

    def votes(r, weighted):
        n = np.where(r[:, None], e, a)
        first, last = np.sign(n), np.sign(b)*(r == late)[:, None]
        if not weighted:
            return (first+last).sum(1)
        vote = (first*(first == last)).sum(1)
        near = first/(1.+2500*(abs(n)-.358*RATE)**2)
        far = last/(1.+2500*(abs(b)-.699*RATE)**2)
        return np.where(vote != 0., vote, (near+far).sum(1))
    rnet = head(rev, 'Rnet')
    z = np.column_stack([votes(fixed, True), votes(rev, False), head(rev, 'Plain'),
                         rnet+head(~rev, 'Rnet'), head(rev, 'Rnet', True), rnet])
    decisions = np.where(mask[:, None] == 3, (z >= 0) ^ ((g/f).real < 0)[:, None], mask[:, None] == 2)
    return decisions, z, np.column_stack([rev, fixed])


def grouped(x):
    """Count directly within each of 4 slices instead of indexed additions."""
    return np.stack([np.stack([x[(ARM == a) & ((LEFT != RIGHT) == panel)]
                              .reshape(40, -1, *x.shape[1:]).sum(1, dtype='i8')
                               for panel in (0, 1)], 1) for a in (0, 1)], 1)


def confirm(out, raw, label, spec, y, data, stats):
    s = out['state'][I, R, 2]
    start = out['prefix'][I, R, 4]
    flags, mistakes, high, classifiers, bitcodes = [], [], [], [], []
    for k in (0, 1):
        ids = out['lookup'][k]
        end = out['tail'][ids[:, -1]]
        eyes = out['each'][ids[:, :3]]
        mask = out['mask'][:, k]
        args = s, start, end, eyes, bool(k), mask
        old = cross_check(*args)[1]
        new = matched(*args)
        net, z, role = reconstruct(*args, spec)
        pred = np.column_stack([old, new, net])
        same(pred, out['extra'][:, k])
        audit.gap(z, out['values'][:, k], stats, 'roles', 1.e-8)
        same(role, out['stages'][:, k])
        assert ((1 << pred.astype(int)) & mask[:, None]).all()
        reply = (MODE > 0) & (raw['flip'][I] == out['address'][:, k]+1)
        errors = []
        for bit in (reply, ~reply):
            forced = np.column_stack([out['policies'][ROW, k, :, bit.astype(int)], pred])
            errors.append(forced != y[:, None])
        e = np.stack(errors, -1)
        bitcodes.append(e)
        mistakes.append(19*e[..., 0]+e[..., 1])
        logits = np.column_stack([out['margins'][:, k, 2], z[:, 2], z[:, 5]])
        h = (1/(1+np.exp(-abs(logits)))) >= .95
        high.append(h)
        flags.append(h & e[:, [4, 12, -1], 0])
        classifiers.append(role != (label[0] in 'LR'))
        stats['extra_readouts'] += pred.size
    clocks = out['choice'][:, [0, 1, -1]]
    for j, clock in enumerate(clocks.T):
        for key, arrays in [('loss', mistakes), ('high', high), ('high_wrong', flags),
                            ('routing', classifiers)]:
            selected = np.where(clock[:, None] == 1, arrays[1], arrays[0])
            same(grouped(selected), data[key][:, :, :, j])
        same(grouped(clock), data['late'][:, :, :, j])
    return bitcodes[1]


def paired(observed, labels, errs, expected, stats):
    # Keys below come from dense, fully expanded images. Other 5 pairs and
    # nominal metadata have already been checked equal in the caller.
    for task in (0, 1):
        if task == 0:
            x, b = observed[1:]
            same(labels[1], labels[2])
            old, new = errs[1:]
            arm, condition = ARM, LEFT != RIGHT
        else:
            x, b = observed[0][::2], observed[0][1::2]
            same(labels[0][::2], 1-labels[0][1::2])
            old, new = errs[0][::2], errs[0][1::2]
            arm, condition = ARM[::2], LEFT[::2] != RIGHT[::2]
        diff = (x != b).any(-1)
        assert diff[:, 0].all() and not diff[:, 1:].any()
        stats['LR_pairs' if task == 0 else 'F_pairs'] += len(old)
        for a, p in product([0, 1], repeat=2):
            idx = (arm == a) & (condition == p)
            left, right = old[idx], new[idx]
            for j, cell in enumerate([~left & ~right, ~left & right, left & ~right, left & right]):
                v = cell.reshape(40, -1, 16, 2).sum(1)
                same(v[:, :, 0]*19+v[:, :, 1], expected[:, task, a, p, :, j])


def contrast_check(g):
    with (HERE/'contrasts.csv').open(encoding='utf8', newline='') as f:
        stored = list(csv.DictReader(f))
    assert len(stored) == 38
    keep = g['keep']
    for n, item in enumerate(stored):
        arm, idx = divmod(n, 19)
        name = HEAD[idx] if idx < 15 else ('Drop' if idx == 18 else 'J')
        assert item['arm'] == 'XY'[arm] and item['baseline'] == name and int(item['index']) == n
        if idx < 15:
            loss = g['loss'][keep, :, arm, :, 2, :].sum((1, 2))
            d = loss[:, idx]-loss[:, 15]
            total = 82944
        elif idx == 15:
            risk = g['high_wrong'][keep, :, arm, :, 2, :].sum((1, 2))
            d = 20*(risk[:, 0]-risk[:, 2])
            total = 82944
        elif idx == 16:
            flip = g['pair'][keep, :, 0, arm, :, :, 1:3].sum((1, 2, 4))
            d = flip[:, 4]-flip[:, 15]
            total = 27648
        else:
            correct = g['pair'][keep, :, 1, arm, :, :, 0].sum((1, 2))
            d = correct[:, -1]-correct[:, HEAD.index(name)]
            total = 13824
        assert int(item['n']) == total and int(item['net20']) == d.sum()
        assert sha256(d.astype('<i8').tobytes()).hexdigest() == item['paired']
        u = np.sign(d)
        wins, losses = int((u == 1).sum()), int((u == -1).sum())
        sample = wins+losses
        assert int(item['wins']) == wins and int(item['losses']) == losses
        assert int(item['ties']) == len(u)-sample
        tail = 0
        for j in range(sample+1):
            if abs(2*j-sample) >= abs(wins-losses):
                tail += math.comb(sample, j)
        prob = tail/(2**sample)
        assert float(item['p']) == prob
        order = np.random.default_rng([451920, n]).integers(108, size=(20000, 108))
        freq = np.bincount((order+108*np.arange(20000)[:, None]).ravel(),
                           minlength=2160000).reshape(20000, 108)
        lo, hi = np.partition(freq @ d, [499, 19499])[[499, 19499]]
        assert (lo, hi) == (int(item['lower20']), int(item['upper20']))
        assert abs(float(item['gain_pp'])-d.sum()/20/total*100) < 1.e-10
        better = prob*38 < .05 and wins > losses and lo > 0 and d.sum() > 0
        worse = prob*38 < .05 and wins < losses and hi < 0 and d.sum() < 0
        assert item['verdict'] == ('better' if better else 'worse' if worse else 'unresolved')
    return (all(stored[k]['verdict'] == 'better' for k in [23, 34, 35, 37]) and
            int(stored[36]['net20']) >= 0 and not g['failure'].any())


def table_check(g):
    with (HERE/'results.csv').open(encoding='utf8', newline='') as f:
        results = list(csv.DictReader(f))
    with (HERE/'pairs.csv').open(encoding='utf8', newline='') as f:
        pairs = list(csv.DictReader(f))
    assert len(results) == 1152 and len(pairs) == 192
    seen, keys = set(), set()
    for row in results:
        arm, panel = 'XY'.index(row['arm']), row['panel']
        k, head = ['014', '034', 'I'].index(row['clock']), HEAD.index(row['reader'])
        m = row['motion']
        seen.add((arm, panel, m, k, head))
        relevant = [j for j, name in enumerate(LAW) if m == 'All' or name[0] == m]
        def take(key, which=None):
            x = g[key][g['keep']][:, relevant, arm, :, k]
            if panel != 'All':
                x = x[:, :, 'SA'.index(panel)]
            return int((x if which is None else x[..., which]).sum())
        for label, key in [('n','n'), ('dual','dual'), ('late','late'), ('gb_fallback','fallback')]:
            assert int(row[label]) == take(key)
        assert int(row['wrong20']) == take('loss', head)
        assert abs(take('loss', head)*5/take('n')-float(row['error_pct'])) < 1.e-9
        if head in [4, 12, 15]:
            h = [4, 12, 15].index(head)
            assert int(row['high']) == take('high', h) and int(row['high_wrong']) == take('high_wrong', h)
        if head in (10, 11, 12, 14, 15):
            assert int(row['stage_error']) == take('routing', int(head == 10))
    for row in pairs:
        a, p, h = 'XY'.index(row['arm']), row['panel'], HEAD.index(row['reader'])
        t = ('LR', 'F').index(row['pair'])
        keys.add((a, p, h, t))
        v = g['pair'][g['keep']][:, :, t, a, :, h, :]
        if p != 'All':
            v = v[:, :, 'SA'.index(p)]
        hist = v.reshape(-1, 4).sum(0)
        same(hist, [int(row[k+'20']) for k in ['BothCorrect','CorrectWrong','WrongCorrect','BothWrong']])
        assert 20*int(row['n']) == hist.sum()
        assert int(row['flips20']) == hist[[1, 2] if not t else [0, 3]].sum()
    assert len(seen) == len(results) and len(keys) == len(pairs)


def verify(lock, redo):
    assert __debug__ and digest(HERE/'bound.json') == lock
    for name, h in json.loads((HERE/'bound.json').read_bytes()).items():
        assert digest(REPO/name) == h
    g = load(HERE/'groups.npz')
    result = json.loads((HERE/'summary.json').read_bytes())
    assert result['lock'] == lock and result['readers'] == HEAD and result['laws'] == LAW
    for k, v in load(HERE/'design.npz').items():
        same(g[k], v)
    for block in range(6):
        part = slice(20*block, 20*(block+1))
        same(g['seed'][part], 1481200000+100*block+np.random.default_rng([451801, 10, block]).permutation(20))
        same(g['keep'][part], np.random.default_rng([451802, 10, block]).permutation(20) < 18)
    same(g['flip'], [np.random.default_rng([451803, x]).integers(1, 5) for x in g['seed']])
    table_check(g)
    assert result['success'] == contrast_check(g)
    print('ROLE_TABLES', 1152, 192, 38, flush=True)
    spec = json.loads((HERE/'trained.json').read_bytes())
    models, grid = audit.load_models(), check()
    base = json.loads((ROOT/'model.json').read_bytes())
    trained = json.loads((ROOT/'dual/trained.json').read_bytes())
    base['heads'] = [base['reader'], trained['K'], trained['J']]
    selector = json.loads((ROOT/'risk/selector.json').read_bytes())
    overall = Counter()
    for j in range(3):
        path = HERE/f'audit_{j:02d}.json'
        seal = dict(lock=lock, groups=digest(HERE/'groups.npz'), shard=j,
                    auditor=digest(REPO/'b4519b_check.py'))
        if redo or not path.exists():
            part = slice(40*j, 40*j+40)
            stats = Counter()
            issues = []
            for q, suffix in enumerate(('', 'T')):
                banks, labels, errors, common = [], [], [], {}
                for first in 'FLR':
                    law = first+suffix
                    now = perf_counter()
                    raw, out = (load(HERE/f'{law}_{j:02d}_{tag}.npz') for tag in ['raw', 'out'])
                    for col in ['seed', 'keep', 'flip']:
                        same(raw[col], g[col][part])
                    for col in ['white', 'entry', 'hom', 'width', 'polarity', 'flip', 'parameters']:
                        same(raw[col], common.setdefault(col, raw[col]))
                    with patch.object(optics, 'poses', trajectory):
                        checked = optics.validate(raw, law, grid)
                    stats['optical_checks'] += checked['prefix_images']+checked['expanded_tail_images']
                    ref, failures, y, _ = all_results(raw, out, base, models, selector, stats)
                    data = {k:g[k][part, LAW.index(law)] for k in
                            ['n', 'late', 'loss', 'high', 'high_wrong', 'routing', 'fallback', 'dual']}
                    for k in ['n', 'late', 'dual', 'fallback']:
                        same(data[k], ref[k][..., [0, 1, 11]])
                    same(data['loss'][..., :8], ref['loss'][:, :, :, [0, 1, 11]])
                    errors.append(confirm(out, raw, law, spec, y, data, stats))
                    banks.append(raw)
                    labels.append(y)
                    issues.append(failures)
                    print('ROLE_REVIEW', j, law, round(perf_counter()-now, 2), flush=True)
                obs = []
                for raw, ids in zip(banks, symbols(banks), strict=True):
                    source = source_ids(raw, CASE, audit.SCHEDULES[1])[0]
                    obs.append(ids[source, [0, 1]])
                paired(obs, labels, errors, g['pair'][part, q], stats)
            same(g['failure'][part], np.logical_or.reduce(issues))
            dump(path, dict(**seal, stats={k:v.item() if isinstance(v, np.generic) else v
                                           for k, v in stats.items()}))
        audit_result = json.loads(path.read_bytes())
        values = audit_result.pop('stats')
        assert audit_result == seal
        for key, v in values.items():
            if key.startswith('max_'):
                overall[key] = max(overall[key], v)
            else:
                overall[key] += v
    assert overall['optical_checks'] == 216000
    assert overall['packets'] == 368640 and overall['extra_readouts'] == 368640*8
    assert overall['conditional_answers'] == 368640*16
    assert overall['F_pairs'] == 30720 and overall['LR_pairs'] == 61440
    for k, v in [('packets', 'packets'), ('protected_failures', 'failed'),
                 ('true_eye_paths', 'paths'), ('erased_eye_paths', 'erased')]:
        assert overall[k] == result['all'][v]
    assert abs(overall['max_position']-result['all']['max_error']) < 1.e-10
    dump(HERE/'audit.json', dict(lock=lock, totals=dict(overall), results=1152, pairs=192,
                                 tests=38, verdict=result['success']))
    print('ROLE_VERIFIED', overall['packets'], result['success'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    ap.add_argument('--redo', action='store_true')
    args = ap.parse_args()
    verify(args.lock, args.redo)
