"""B45.19a descriptive diagnosis. No fitting, threshold selection or new tests.

Exercise the chronological API, exhibit identical six-pair starts, and
compare the X limit to a calculation that knows only the two fault slots.
"""
import argparse
from collections import Counter
from itertools import product
import json
import numpy as np

from b4518_core import TIMES, load, dump, save, same
from b4518d_eyes import MENU
from b4519_design import CLOCKS, HERE, LAWS, SHAPE, paths, verify
from b4519_live import RiskObserver, Query, indicators
from b4519_score import table


def packet(raw, row, late):
    """Assemble only the nine exposures requested by a clock."""
    i, r, m, a, l, h, w = np.unravel_index(row, SHAPE)
    slots = MENU[late]
    images = np.zeros((9, 2, 19200), 'u1')
    images[:4] = raw['white'][i].reshape(4, 2, -1)
    images[4] = raw['entry'][i, r].reshape(2, -1)
    edges = np.r_[0, raw['counts'].ravel().cumsum(dtype='i8')]
    for j, t in enumerate(slots[5:]):
        for eye, window in enumerate((l, h)):
            reverse = int(m and raw['flip'][i] == j+1)
            source = 1-w+2*a if t == (5, 6, 8, 9)[window] else w
            plane = 2*int(raw['link'][i, r, reverse, source, t-5])+eye
            s = slice(edges[plane], edges[plane+1])
            images[5+j, eye, raw['index'][s]] = raw['pixels'][s]
    return dict(gray=images.reshape(9, 2, 120, 160), hom=raw['hom'][i], times=TIMES[slots],
                width=raw['width'][i, slots], polarity=raw['polarity'][i, slots])


def chronological(raw, out, row):
    action = int(out['choice'][row, -1])
    sample = packet(raw, row, action)
    observer = RiskObserver(sample['hom'])
    inputs = [sample[k] for k in ('gray', 'width', 'polarity', 'times')]
    for j, t in enumerate(zip(*inputs, strict=True)):
        assert observer.expected_seconds == t[-1]
        value = observer.push(*t)
        if j == 5:
            assert value['clock'] == ('014', '034')[action]
            np.testing.assert_allclose(value['early_minus_late'], out['delta'][row, :2],
                                       atol=1.e-9, rtol=0.)
        elif j != 8:
            assert value is None
    assert isinstance(value, Query)
    assert value.seconds == sample['times'][5+out['address'][row, action]]
    assert sum(1 << k for k in value.candidates) == out['mask'][row, action]
    assert value.alarm == out['alarm'][row, action]
    for bit in (0, 1):
        result = value.resolve(bit)
        for k, tag in enumerate('HKJ'):
            assert result['forced'][tag] == out['policies'][row, action, k+2, bit]
    report = indicators(observer)
    assert abs(report['J_margin']-out['margins'][row, action, 2]) < 1.e-6
    return sample, result['forced']['J'], report['J_preference']


def packets(raw, out, j, law, stats):
    for i, arm in product(range(40), range(2)):
        k = i+j*40
        r, mode = k % 2, k//2 % 2
        left = k//4 % 4
        right = (left+k//16) % 4
        world = (k//64+LAWS.index(law)) % 2
        row = np.ravel_multi_index((i, r, mode, arm, left, right, world), SHAPE)
        chronological(raw, out, row)
        stats['stepped'] += 1
        stats['conditional_answers'] += 6
        stats['selected_'+('014', '034')[out['choice'][row, -1]]] += 1


def class_indices(raw, i, arm, positive):
    # Which rows match when both sides report F's forward or C's unsplit direction?
    rows = np.arange(np.prod(SHAPE)).reshape(SHAPE)[i, 0, 0, arm].ravel()
    left, right, world = np.indices((4, 4, 2)).reshape(3, -1)
    if positive is None:
        mask = (left != 0) & (right != 0) if arm else np.ones(len(rows), bool)
    else:
        mask = (left != 0) & (right != 0) & (world == positive)
        if not arm:
            mask |= (left == 0) & (right == 0) & (world != positive)
    return rows[mask]


def true_link(raw, out, rows):
    i, r, m, a, l, h, w = np.unravel_index(rows, SHAPE)
    z = raw['actual'][i, w][:, [4, 10]]
    measured = np.stack([out['prefix'][i, r, 4], out['tail'][out['lookup'][0, rows, -1]]], 1)
    align = ((z[:, :, 1]-z[:, :, 0])*(measured[:, :, 1]-measured[:, :, 0])).sum(2)
    assert (align != 0.).all()
    return np.logical_xor.reduce(align < 0., 1)


def examples(f, c):
    i = int(np.flatnonzero(f[0]['keep'])[0])
    positive = int(f[0]['parameters'][i, 3] < 0)
    ident = int(f[0]['seed'][i])
    sample_info = dict(group=ident, row_in_shard=i, rig=0, execution=0, members=[])
    first, clock = None, None
    for arm, ((raw, out), tag) in product(range(2), [(f, 'F'), (c, 'C')]):
        subset = class_indices(raw, i, arm, positive if tag == 'F' else None)
        assert len(subset) == {('F', 0):10, ('F', 1):9, ('C', 0):32, ('C', 1):18}[tag, arm]
        error = out['policies'][subset, :, 4, 0] != true_link(raw, out, subset)[:, None]
        high = np.abs(out['margins'][subset, :, 2]) >= np.log(19.)
        for row in subset:
            obs, _, _ = chronological(raw, out, row)
            if first is None:
                first = obs
                clock = int(out['choice'][row, -1])
            for key in obs:
                same(obs[key] if key == 'hom' else obs[key][:6],
                     first[key] if key == 'hom' else first[key][:6])
            assert out['choice'][row, -1] == clock
        sample_info['members'].append(dict(arm='XY'[arm], motion=tag, n=len(subset),
                                          wrong=error.sum(0).tolist(),
                                          high_wrong=(error & high).sum(0).tolist()))
    sample_info['I'] = ('014', '034')[clock]
    # Use the same fault locations and opposite endpoint labels for the two files.
    records = []
    for (raw, out), tag in [(f, 'F'), (c, 'C')]:
        trial = [np.ravel_multi_index((i, 0, 0, 1, 3, 3, w), SHAPE) for w in (0, 1)]
        labels = true_link(raw, out, np.array(trial))
        assert labels[0] != labels[1]
        if tag == 'F':
            w = positive
            target = not labels[w]
        else:
            w = int(labels[1] == target)
        row = int(trial[w])
        sample, guess, score = chronological(raw, out, row)
        dest = HERE/('example_'+tag+'.npz')
        if not dest.exists():
            save(dest, **sample)
        stored = load(dest)
        assert set(stored) == set(sample)
        for k in sample:
            same(stored[k], sample[k])
            same(sample[k] if k == 'hom' else sample[k][:6], first[k] if k == 'hom' else first[k][:6])
        records.append(dict(motion=tag, arm='Y', left='e', right='e', world=w, row=row,
                            truth=int(labels[w]), forced=int(guess), preference=score))
    assert records[0]['truth'] != records[1]['truth']
    sample_info['example'] = records
    return sample_info


def counts():
    """Integer enumeration on X only, before looking at the actual pixels."""
    histograms = {}
    for f, late in product((True, False), (False, True)):
        times = [0, 2 if late else 1, 3]
        def pair(t):
            return (int(w != (t == l)), int(w != (t == r))) if (t < 2) == f else (-1, -1)
        hist = {}
        for w, l, r in product(range(2), range(4), range(4)):
            word = tuple(pair(t) for t in times)
            hist.setdefault(word, [0, 0])[w] += 1
        for key, (n0, n1) in hist.items():
            cell = ('F' if f else 'late', int(late), key[0])
            entry = histograms.setdefault(cell, np.zeros(4, int))
            n = n0+n1
            entry += (n, min(n0, n1), n*int(n0 == n1), n*int(min(n0, n1) > 0))
    for (tag, late, start), v in histograms.items():
        if tag == 'late':
            expect = [32, 4, 8, 8] if late else [32, 8, 12, 32]
        elif start[0] == start[1]:
            expect = [10, 1, 0, 10] if late else [10, 1, 2, 2]
        else:
            expect = [6, 3, 6, 6] if late else [6, 1, 2, 2]
        same(v, expect)
    return len(histograms)


def analytic(out, f):
    # Per group, add across both rigs and both execution conditions. For X
    # each F prefix corresponds to a left/right sign pair. D and C have one.
    choice = out['choice'].reshape(*SHAPE, 12)[:, :, :, 0]
    if f:
        pair = []
        for l, r in product(range(2), repeat=2):
            # l=0 means flip at a. l=1 means no flip at a.
            x = choice[:, :, :, l, r, 0]
            same(x, choice[:, :, :, 1-l, 1-r, 1])
            pair.append(x)
        agrees_late = pair[0]+pair[3]
        differs_late = pair[1]+pair[2]
        lower = 4+2*differs_late
        ties = 8+4*differs_late-2*agrees_late
        mixed = 8+4*differs_late+8*agrees_late
    else:
        first = choice[:, :, :, 0, 0, 0]
        assert (choice == first[:, :, :, None, None, None]).all()
        lower = 8-4*first
        ties = 12-4*first
        mixed = 32-24*first
    return np.stack([lower, ties, mixed], -1).sum((1, 2))


def summary(data, expected, geometric):
    rows = []
    use = data['keep']
    for j, law in enumerate(LAWS):
        for a, c in product(range(2), range(12)):
            def value(v):
                return int(v[use, j, a, :, c].sum())
            names = ('n', 'late', 'different_I', 'high', 'high_wrong', 'cost', 'dual', 'fallback')
            row = {key:value(data[key]) for key in names}
            for k, head in enumerate(('G', 'B', 'H', 'K', 'J', 'T', 'T2', 'E')):
                row[head+'_20'] = value(data['loss'][..., k])
            row['E6'] = value(geometric)
            for k, field in enumerate(('formula_lower', 'formula_tied', 'formula_ambiguous')):
                row[field] = int(expected[use, j, c, k].sum()) if not a else ''
            rows.append(dict(law=law, arm='XY'[a], clock=CLOCKS[c], **row))
    return rows


def support(out, bounds):
    # A sufficient certificate for equality of I and Z on the measured support.
    t = out['turn']
    back = t.min(1) < 0.
    if back.any():
        bounds['smallest_peak_reverse'] = min(bounds['smallest_peak_reverse'],
                                               float((-t[back].min(1)).min()))
    if (~back).any():
        delta = t[~back, 0]-t[~back, 1]
        bounds['largest_forward_difference'] = max(bounds['largest_forward_difference'],
                                                     float(np.abs(delta).max()))
    bounds['count'] += len(t)
    bounds['unequal'] += int((out['choice'][:, -1] != out['choice'][:, CLOCKS.index('Z')]).sum())


def certificate(bounds):
    raw = json.loads((HERE/'support.json').read_bytes())['linear']['I']
    a, b, c = -np.asarray(raw['coefficients'])
    r = raw['offset']
    assert min(a, b, c) > 0 and 0. < r < c
    # For peak reverse m and the other reverse y in [0, m], the first
    # two penalties sum to (a/2+b)m+(a/2-b)y. The minimum is at y=0 or y=m.
    bounds['sufficient_reverse'] = float(r/min(a, a/2+b))
    bounds['sufficient_forward'] = float(np.arcsin(np.sqrt(r/c)))
    bounds['certified'] = (bounds['smallest_peak_reverse'] > bounds['sufficient_reverse']
                           and bounds['largest_forward_difference'] < bounds['sufficient_forward'])
    if bounds['certified']:
        assert bounds['unequal'] == 0
    return bounds


def main(lock):
    verify(lock)
    group = load(HERE/'groups.npz')
    geometric = load(HERE/'template_groups.npz')['E6']
    stats = Counter()
    stats['analytic_cells'] = counts()
    bounds = dict(smallest_peak_reverse=4., largest_forward_difference=0., count=0, unequal=0)
    expected = np.zeros((200, 6, 12, 3), int)
    for j in range(5):
        for k, law in enumerate(LAWS):
            raw, out = map(load, paths(law, j))
            packets(raw, out, j, law, stats)
            support(out, bounds)
            expected[j*40:j*40+40, k] = analytic(out, law[0] == 'F')
            if not j and law == 'F':
                first = raw, out
            if not j and law == 'C':
                dump(HERE/'witness.json', examples(first, (raw, out)))
        print('RISK_STREAM', j, stats['stepped'], flush=True)
    for z in (0, 1):
        values = expected[:, [0, 1+z, 3, 4+z]].sum(1)
        for m, name in enumerate(('lower', 'tied', 'ambiguous')):
            delta = group[name][:, z, 0]-values[..., m]
            stats['comparisons_'+name] += delta.size
            stats['differences_'+name] += int((delta != 0).sum())
    table('motion.csv', summary(group, expected, geometric))
    assert stats['stepped'] == 2400 and stats['conditional_answers'] == 14400
    dump(HERE/'stream.json', dict(lock=lock, support=certificate(bounds), **stats))
    print('RISK_DIAG', dict(stats))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
