"""Check the supplemental paired drift intervention and decisions by alternative calculations.

This program never imports the synthetic renderer, trained estimator or stress score code.
It reconstructs the unseen neutral-trajectory drift with complex coordinates.
"""
import argparse
import csv
from collections import Counter
from itertools import product
import json
import math
from time import perf_counter
import numpy as np
from b4514_packets import references
from b4515k_verify import maps
from b4518_core import same, ROOT, REPO, digest, dump, load, check
from b4518_audit import (measurements, load_models, recover_clock, alternate, dual_pass, neural, audit,
                        TICKETS, gap, TIME)
from b4518_optics import validate, poses, darkroom, close

HERE = ROOT/'probe'
LAWS = ('F', 'D', 'FT', 'DT')
COLUMNS = ('014', '034', 'C', 'Phase', 'Memory', 'Rule')
DECODERS = ('G', 'B', 'P', 'K', 'H', 'T')
SHAPE = (40, 2, 2, 8, 2)


def design(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    for k, v in json.loads((HERE/'bound.json').read_bytes()).items():
        assert digest(REPO/k) == v
    base = check()
    held = load(HERE/'design.npz')
    for i in range(20):
        span = slice(i*20, (i+1)*20)
        order = np.random.default_rng([451801, 3, i]).permutation(20)
        ids = np.random.default_rng([451802, 3, i]).permutation(20)
        same(held['seed'][span], 1474800000+100*i+order)
        same(held['keep'][span], ids < 18)
    assert all(not set(held['seed']) & set(base[k+'_seed']) for k in ('fit', 'dev', 'test'))
    return base, held


def optical(nominal, varied, base, law, stats):
    a = validate(nominal, law, base)
    stats['N_images'] += a['prefix_images']+a['expanded_tail_images']
    for k in ('white', 'entry', 'seed', 'hom', 'parameters', 'keep', 'width', 'jitter', 'polarity',
              'beta', 'radiometry', 'slope', 'envelope', 'ghosts', 'flip', 'amplitude'):
        same(nominal[k], varied[k])
    same(nominal['actual'][:, :, [4, 10]], varied['actual'][:, :, [4, 10]])
    moved = maps(varied)
    counts = varied['counts'].reshape(-1)
    offset = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    start = 0
    for i, seed in enumerate(nominal['seed']):
        gain = np.random.default_rng([451808, int(seed)]).choice([-.1, .1])
        assert gain == varied['amplitude'][i]
        # A raised cosine on each open interval equals the sine-squared pulse.
        t = TIME[:, None]+varied['width'][i, :, None]*np.arange(-4, 5)/8
        def hump(center):
            z = t-center
            return np.where(abs(z) < .47, .5*(1+np.cos(np.pi*z/.47)), 0.)
        f, d = hump(1.5), hump(.5)
        assert .10*np.pi/.94+1.10 < 1.70 and .65-.10*np.pi/.94 > 0.
        assert 2*.10*(np.pi/.94)**2 < 2.24
        actual = f if law.startswith('F') else d
        turn = np.stack([actual, actual, np.zeros_like(d), f+d, actual, actual])
        turn = turn*gain*varied['parameters'][i, 2]
        assert not turn[:, :5].any() and not turn[:, -1].any()
        prior = poses(nominal, i, law)
        center = prior.mean(3, keepdims=True)
        rotated = center+(prior-center)*np.exp(1j*turn[..., None])
        off = varied['jitter'][i, :, 0]+1j*varied['jitter'][i, :, 1]
        xy = varied['actual'][i]
        expected = rotated[:2, :, 4]-off[None, :, None]
        close(xy[..., 0]+1j*xy[..., 1], expected)
        length = int(varied['length'][i])
        images = np.zeros((2*length, 19200), 'u1')
        segment = slice(offset[start*2], offset[(start+length)*2])
        rows = np.repeat(np.arange(2*length), counts[2*start:2*(start+length)])
        indices = varied['index'][segment]
        assert (np.diff(19200*rows+indices) > 0).all()
        images[rows, indices] = varied['pixels'][segment]
        images = images.reshape(-1, 2, 19200)
        assert len({v.tobytes() for v in images}) == length
        index = varied['link'][i]-start
        same(np.unique(index), np.arange(length))
        for rig in (0, 1):
            view = images[index[rig]]
            for cam in (0, 1):
                hom = (varied['hom'] if rig == 0 else moved)[i, cam]
                darkroom(hom, cam, rotated, varied, i, view, law.endswith('T'))
        start += length
        stats['S_images'] += 12+288
    assert start == len(varied['counts'])


def literal(x, mask, times):
    """Exact station angles from the two pulse formulae, no generator or label calls."""
    z = x[..., 0]+1j*x[..., 1]
    u = z[:, :, 1]-z[:, :, 0]
    h = np.sign(np.angle((u[:, 2]/u[:, 1])**2))
    phi = np.angle(u[:, 5:]/u[:, 4:5])*h[:, None]
    vel = ((phi[:, 3]+np.pi/2) % np.pi)/.983
    rate = np.pi/1.864
    def cost(early, side):
        diff = []
        for j, t in enumerate(times[5:8]):
            if early:
                estimate = side*rate*(.358 if t == .375 else .716) if t < 1 else (
                    side*np.pi/2+(t-1.017)*vel.clip(.65, 1.05))
            else:
                estimate = t*vel.clip(.8, 1.1) if t < 1 else (
                    .983*vel.clip(.8, 1.1)+side*rate*(.216 if t == 1.25 else .574))
            residual = phi[:, j]-estimate
            diff.append((residual-np.pi*np.round(residual/np.pi))**2)
        return np.minimum(np.minimum(diff[0]+diff[1], diff[0]+diff[2]), diff[1]+diff[2])
    values = np.column_stack([cost(group, sign) for group in [True, False] for sign in [1, -1]])
    candidate = values <= values.min(axis=1, keepdims=True)+1.e-12
    branch = np.where(candidate, np.arange(4), 9).min(axis=1)
    vote = (np.cos(phi[:, 3]) < 0) ^ ((branch % 2) == 0)
    bit = np.where(mask == 3, vote, mask == 2)
    return np.column_stack([bit, bit]), values, candidate.sum(1) > 1


def readouts(raw, pred, law, spec, old, stats):
    state, prefix, tail = measurements(raw, pred, old[-1], stats)
    case = np.indices(SHAPE).reshape(5, -1)
    i, r, m, _, w = case
    n = len(i)
    rec = {k:v.reshape(n, *v.shape[5:]) for k, v in pred.items() if v.shape[:5] == SHAPE}
    common = alternate(raw, TICKETS[2], law, case)[0][:, 0]
    dyn, _ = recover_clock(state[i, r], prefix[0][i, r, 4], tail[0][common], spec['timing'])
    pick = np.column_stack([np.zeros(n), np.ones(n), dyn[:, [6, 5, 1, 3]] == 5]).astype(int)
    same(pick, rec['choice'])
    rows = []
    for slot, t in enumerate([TICKETS[2], TICKETS[5]]):
        frames, rotation = alternate(raw, t, law, case)
        same(frames[:, 0], common)
        x, d, info = [np.concatenate((a[i, r], b[frames]), 1)
                      for a, b in zip(prefix, tail, strict=True)]
        refs = references(dict(center=x, actual=raw['actual'][i, w][:, t], rotation=rotation,
                               envelope=raw['envelope'][i]))
        assert not refs['bad_input'].any()
        y = refs['truth']
        g = audit.gauges(d, info, raw['width'][i][:, t], raw['polarity'][i][:, t], old[0])
        _, sample, lookup = np.unique(np.column_stack([i, r, frames]), axis=0,
                                      return_inverse=True, return_index=True)
        records = []
        for start in range(0, len(sample), 384):
            q = sample[start:start+384]
            records.append(dual_pass(x[q], g[q], TIME[t], old, stats))
        query, mask, cuts, basis, strict, hard = (np.concatenate(a)[lookup.reshape(-1)] for a in zip(*records, strict=True))
        different = cuts != strict
        assert not (different & refs['true_paths']).any()
        stats['strict_path_differences'] += int(different.sum())
        stats['strict_conditional_differences'] += int((basis != hard).sum())
        same(basis, hard)
        same(cuts, rec['cuts'][:, slot])
        same(mask, rec['mask'][:, slot])
        same(query, rec['address'][:, slot])
        assert ((mask & (1 << y)) != 0).all()
        assert not (refs['true_paths'] & (cuts % 4 != 0)).any()
        _, heads = neural(x, g, state[i, r], TIME[t], spec['reader'], mask)
        rule, scores, tie = literal(x, mask, TIME[t])
        gap(scores, rec['cost'][:, slot], stats, 'template', 1.e-10)
        bits = np.concatenate([basis, heads, rule[:, None]], axis=1)
        same(bits, rec['policies'][:, slot])
        check = np.arange(n)[:, None], np.arange(6)[None, :]
        flag = (m == 1) & (query == raw['flip'][i]-1)
        true = bits[check+(flag.astype(int)[:, None],)] != y[:, None]
        wrong = bits[check+(1-flag.astype(int)[:, None],)] != y[:, None]
        same(y[::2], 1-y[1::2])
        rows.append(dict(twins=(frames[::2] == frames[1::2]).all(1).repeat(2),
                         loss=19*true+wrong, correct=true, flipped=wrong,
                         dual=mask == 3, status=flag, tie=tie))
        stats['packets'] += n
        stats['answers'] += bits.size
        stats['paths'] += cuts.size
    records = {}
    for tag in rows[0]:
        values = np.stack([d[tag] for d in rows], axis=1)[np.arange(n)[:, None], pick]
        if tag == 'twins':
            values = values[::2] & (pick[::2] == pick[1::2])
        records[tag] = values
    records['late'] = pick
    def add(value):
        shape = (40, 2, 2, 2, 4, -1, 6, *value.shape[2:])
        return value.reshape(shape).sum((1, 2, 4, 5)).swapaxes(0, 1)
    return {k:add(v) for k, v in records.items()}


def stats_review(ref):
    with (HERE/'contrasts.csv').open(encoding='utf8', newline='') as f:
        report = list(csv.DictReader(f))
    assert len(report) == 36
    for j, row in enumerate(report):
        assert int(row['index']) == j
        def extract(prefix, method):
            ix = 'RM'.index(row['arm']), 'NS'.index(row[prefix+'panel']), ref['keep']
            c = COLUMNS.index(row['reference'] if prefix else 'C')
            if method == '-':
                return ref['twins'][ix+(c,)]
            return ref['loss'][ix+(c, DECODERS.index(method))]
        v = extract('reference_', row['against'])-extract('', row['reader'])
        a, b = sum(v > 0), sum(v < 0)
        n = int(a+b)
        assert len(v) == 360 and int(v.sum()) == int(row['net'])
        assert (a, b) == (int(row['wins']), int(row['losses']))
        p = min(1., sum(math.comb(n, k) for k in range(int(min(a, b))+1))*2/(2**n))
        assert p == float(row['p'])
        rng = np.random.PCG64([451809, j])
        dist = []
        for _ in range(100):
            z = rng.random_raw(72000)
            z = z[z >= 2**64 % 360]
            while len(z) < 72000:
                more = rng.random_raw(72000-len(z))
                z = np.r_[z, more[more >= 2**64 % 360]]
            dist.extend(v[(z % 360).reshape(200, 360)].sum(1).tolist())
        dist.sort()
        assert (dist[499], dist[19499]) == (int(row['lower']), int(row['upper']))
        label = 'unresolved'
        if p < .05/36:
            if a > b and v.sum() > 0 and dist[499] > 0:
                label = 'better'
            if a < b and v.sum() < 0 and dist[19499] < 0:
                label = 'worse'
        assert label == row['verdict']


def main(lock, first, stop, name):
    base, hold = design(lock)
    stats = Counter()
    models = load_models()
    spec = json.loads((ROOT/'model.json').read_bytes())
    reference = load(HERE/'groups.npz')
    same(reference['keep'], hold['keep'])
    same(reference['seed'], hold['seed'])
    assert not reference['failure'].any()
    for j in range(first, stop):
        begin = perf_counter()
        span = slice(40*j, 40*j+40)
        totals = {}
        for law in LAWS:
            if name and name != law:
                continue
            def get(p, suffix):
                return load(HERE/f'{law}_{j:02d}_{p}_{suffix}.npz')
            n, s = get('N', 'raw'), get('S', 'raw')
            same(n['seed'], hold['seed'][span])
            same(n['keep'], hold['keep'][span])
            optical(n, s, base, law, stats)
            for h, (p, raw) in enumerate(zip('NS', (n, s), strict=True)):
                panel = readouts(raw, get(p, 'out'), law, spec, models, stats)
                for key, v in panel.items():
                    if (h, key) not in totals:
                        totals[h, key] = np.zeros_like(v)
                    totals[h, key] += v
        if not name:
            for (h, key), value in totals.items():
                same(value, reference[key][:, h, span])
        print('STRESS_AUDIT', j, stats['packets'], round(perf_counter()-begin, 2), flush=True)
    if not name and first == 0 and stop == 10:
        stats_review(reference)
        dump(HERE/'review.json', dict(manifest=lock, exact_at_original_margin=True, **stats, contrasts=36))
    print('CHECKED', stats, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock', required=True)
    p.add_argument('--first', default=0, type=int)
    p.add_argument('--stop', default=10, type=int)
    p.add_argument('--law', choices=LAWS)
    args = p.parse_args()
    main(args.lock, args.first, args.stop, args.law)
