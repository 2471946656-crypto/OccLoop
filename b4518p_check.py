"""Independent B45.18a reconstruction. No sampling or scheduling code is called."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
from time import perf_counter
import numpy as np
from b4518_core import ROOT, REPO, digest, dump, load, same, check
from b4518_optics import validate, poses, TICKS, TIME, close
from b4518i_check import recount, load_models

HERE = ROOT/'pause'
TAGS = ['014', '034', 'C', 'Phase', 'Memory', 'Rule', 'U', 'V']
READERS = list('GBPKHT')


def source(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    for path, h in json.loads((HERE/'bound.json').read_bytes()).items():
        assert digest(REPO/path) == h
    grid, new = check(), load(HERE/'design.npz')
    for i in range(20):
        span = slice(i*20, i*20+20)
        same(new['seed'][span], 1476800000+100*i+np.random.default_rng([451801, 5, i]).permutation(20))
        same(new['keep'][span], np.random.default_rng([451802, 5, i]).permutation(20) < 18)
    for i, seed in enumerate(new['seed']):
        assert new['flip'][i] == np.random.default_rng([451803, seed]).integers(1, 5)
    prior = [grid[k+'_seed'] for k in ('fit', 'dev', 'test')]
    for name in ('probe', 'repair'):
        prior.append(load(ROOT/name/'design.npz')['seed'])
    assert not np.isin(new['seed'], np.concatenate(prior)).any()
    for name in json.loads((ROOT/'setup.json').read_bytes())['history']:
        with np.load(REPO/name, allow_pickle=False) as packet:
            for k in packet.files:
                if 'seed' in k.lower():
                    assert not np.isin(new['seed'], packet[k]).any()
    return grid, new


def motion(f, d, suffix):
    # Validate that the modified D at every sampled tap either coincides
    # with the verified F inlet or lies outside the perturbation.
    for k in ('parameters', 'seed', 'white', 'jitter', 'hom', 'width', 'polarity',
              'radiometry', 'beta', 'slope', 'envelope', 'keep', 'flip'):
        same(f[k], d[k])
    same(f['entry'], d['stop'])
    for i, row in enumerate(d['parameters']):
        r, phi, sign, _, u, _, mx, my, dx, dy = row
        assert u*(1+.017*1.5/.16) < np.pi/1.864 and u*100 < 100*np.pi/1.864
        assert u*6*.017/.16**2 < 110
        t = TIME[:, None]+d['width'][i, :, None]*TICKS
        assert np.max(t[:4]) < -.20 and np.min(t[5:]) > .20
        # In the common-stop interval all angular motion vanishes. The
        # centre translation and calibration remain live throughout exposure.
        assert abs(t[4]).max() < .012
        center = mx+1j*my+(dx+1j*dy)*t[4]
        shift = d['jitter'][i, 4, 0]+1j*d['jitter'][i, 4, 1]
        delta = r*np.exp(1j*phi)
        expected = shift+np.stack([center+delta, center-delta], axis=-1)
        prior = poses(f, i, 'F'+suffix)
        close(expected, prior[0, 4])
        close(expected, prior[1, 4])
        close(d['actual'][i, :, 4], f['actual'][i, :, 4])


def read(name):
    with (HERE/(name+'.csv')).open(encoding='utf8', newline='') as r:
        return list(csv.DictReader(r))


def statistics(group, summary):
    for name, digest0 in summary['sha256'].items():
        assert digest(HERE/name) == digest0
    assert not group['failure'].any() and not summary['failed'] and summary['passed']
    assert group['keep'].sum() == 360
    assert summary['upper95'] < .01 and abs((1-summary['upper95'])**360-.05) < 1.e-12
    blocks = set(product('RM', 'NW', ['F', 'D', 'FT', 'DT'], range(10)))
    checks = set(product(blocks, ['all', 'released']))
    total, distinct = Counter(), Counter()
    def index(row):
        return row['arm'], row['panel'], row['law'], int(row['block'])
    for row in read('guard'):
        pop = row['population']
        checks.remove((index(row), pop))
        assert int(row['n']) == (40 if pop == 'all' else 36)*64
        assert float(row['max_error']) <= .02
        assert all(int(row[k]) == 0 for k in ('empty', 'invalid', 'excluded', 'erased', 'outside', 'failed'))
        if pop == 'all':
            for name, key in [('inputs', 'n'), ('paths', 'paths'), ('excluded', 'excluded'), ('erased', 'erased')]:
                total[name] += int(row[key])
                if row['panel'] == 'N' or row['law'][0] == 'D':
                    distinct[name] += int(row[key])
    assert not checks and dict(total) == summary['by_condition'] and dict(distinct) == summary['unique']
    checks = set(product(blocks, TAGS))
    agg = Counter()
    for row in read('strata'):
        a, p, law, j = index(row)
        tick = row['clock']
        checks.remove(((a, p, law, j), tick))
        assert int(row['pairs']) == 576 and int(row['pivotal']) == 144
        for key in ['twins', 'late', *(r+'20' for r in READERS)]:
            agg[a, p, j, tick, key] += int(row[key])
    assert not checks
    checks = set(product('RM', 'NW', TAGS, ('D','DT'), range(10), ('all','released')))
    pairs = Counter()
    for row in read('pairs'):
        a, p, law, j = index(row)
        tick, pop = row['clock'], row['population']
        checks.remove((a,p,tick,law,j,pop))
        n = int(row['n'])
        assert n == (160 if pop == 'all' else 144)
        assert sum(int(row[k]) for k in ('both_right','both_wrong','early_early','late_late')) == n
        pairs[a,p,tick,j,pop] += n-int(row['both_right'])+int(row['both_wrong'])
    assert not checks
    for (a,p,tick,j,pop), num in pairs.items():
        at = slice(40*j,40*j+40)
        twins = group['twins']['RM'.index(a),'NW'.index(p),at,TAGS.index(tick)]
        assert num == (twins.sum() if pop == 'all' else twins[group['keep'][at]].sum())
    shifts = set(product('RM', ['F','D','FT','DT'], range(10), TAGS))
    for row in read('swaps'):
        a, law, j, clock = row['arm'], row['law'], int(row['block']), row['clock']
        shifts.remove((a,law,j,clock))
        nn, nw, wn, ww = (int(row[k]) for k in ('NN', 'NW', 'WN', 'WW'))
        if law[0] == 'F':
            assert nn == nw == wn == ww and int(row['changes']) == 0
        if clock in ('014', '034'):
            assert nn == nw and wn == ww and int(row['changes']) == 0
        assert ww-nn == int(row['lost'])-int(row['rescued'])
        assert max(abs(nn-nw), abs(wn-ww)) <= int(row['changes'])
        agg[a,'N',j,clock,'swaps'] += 20*nn
        agg[a,'W',j,clock,'swaps'] += 20*ww
    assert not shifts
    for a, p, j, clock in product('RM', 'NW', range(10), TAGS):
        assert agg[a,p,j,clock,'swaps'] == agg[a,p,j,clock,'H20']
    checks = set(product('RM', 'NW', TAGS, READERS))
    def loc(a, p, c):
        return 'RM'.index(a), 'NW'.index(p), group['keep'], TAGS.index(c)
    for row in read('results'):
        a, p, clock, who = (row[k] for k in ('arm', 'panel', 'clock', 'reader'))
        checks.remove((a, p, clock, who))
        ix = loc(a, p, clock)
        key = ix+(READERS.index(who),)
        cost = group['loss'][key]
        same(cost, group['correct'][key]*19+group['flipped'][key])
        twins = group['twins'][ix]
        assert int(row['pairs']) == 23040 and int(row['n']) == 46080
        assert int(row['twins']) == twins.sum()
        assert int(row['expected20']) == cost.sum() == 19*int(row['accurate'])+int(row['inaccurate'])
        assert int(row['residual20']) == cost.sum()-20*twins.sum()
        assert (cost >= 20*twins).all()
        assert abs(float(row['error_pct'])-cost.sum()/9216) < 1.e-12
        assert abs(float(row['twin_pct'])-twins.sum()*100/23040) < 1.e-12
        for field in ('late', 'dual', 'overrides'):
            assert int(row[field]) == group[field][ix].sum()
        assert int(row['query_true']) == group['status'][ix].sum()
        if clock == 'U':
            assert int(row['fallback']) == group['fallback'][ix[:3]].sum()
        for field, v in ((who+'20', cost), ('twins', twins), ('late', group['late'][ix])):
            for j, value in enumerate(v.reshape(10, 36).sum(1)):
                assert agg[a, p, j, clock, field] == value
    assert not checks
    order = [('C', '-'), ('V', '-'), ('U', 'G'), ('U', 'B'), ('U', 'T'),
             ('Phase', 'G'), ('Phase', 'B'), ('C', 'H'), ('V', 'H')]
    rows = read('contrasts')
    assert len(rows) == 40
    labels = []
    for j, row in enumerate(rows):
        if j < 36:
            a, p = 'RM'[j//18], 'NW'[(j//9) % 2]
            ref, who = order[j % 9]
            old = p
        else:
            a, old, p, ref, who = 'RM'[(j-36)//2], 'N', 'W', 'U', ('-', 'H')[j % 2]
        assert int(row['index']) == j
        assert (a, p, old, ref, who) == tuple(row[k] for k in
                     ('arm', 'panel', 'reference_panel', 'reference', 'against'))
        now, past = loc(a, p, 'U'), loc(a, old, ref)
        if who == '-':
            delta = group['twins'][past]-group['twins'][now]
            count = 23040
        else:
            delta = group['loss'][past+(READERS.index(who),)]-group['loss'][now+(4,)]
            count = 46080*20
        assert sha256(delta.astype('<i4').tobytes()).hexdigest() == row['paired_sha256']
        w, l = int((delta > 0).sum()), int((delta < 0).sum())
        assert [w,l,360-w-l] == [int(row[k]) for k in ('wins', 'losses', 'ties')]
        num = total = 1
        for i in range(1, min(w, l)+1):
            num = num*(w+l+1-i)//i
            total += num
        prob = min(1., 2*total/(1 << (w+l)))
        assert prob == float(row['p'])
        rng = np.random.Generator(np.random.PCG64([451818,j]))
        values = []
        for _ in range(100):
            z = rng.integers(360, size=72000, dtype=np.int64)
            values.extend(delta[z].reshape(200, -1).sum(1).tolist())
        values.sort()
        assert sha256(np.array(values, dtype='<i4').tobytes()).hexdigest() == row['boot_sha256']
        assert count == int(row['denominator'])
        for field, column, number in [('net', 'gain_pp', int(sum(map(int, delta)))),
                                      ('lo', 'lower_pp', values[499]), ('hi', 'upper_pp', values[19499])]:
            assert number == int(row[field]) and abs(float(row[column])-100*number/count) < 1.e-12
        label = 'unresolved'
        if prob < .05/40 and w > l and delta.sum() > 0 and values[499] > 0:
            label = 'better'
        if prob < .05/40 and w < l and delta.sum() < 0 and values[19499] < 0:
            label = 'worse'
        assert row['verdict'] == label
        labels.append(label)
    def passed(indices):
        return all(labels[i] == 'better' for i in range(36) if i % 9 in indices)
    assert summary['claims'] == dict(degradation_M=labels[-2:] == ['worse']*2,
        specified=passed([2,3,5,6]), simple=passed([1,8]), template=passed([4]))


def main(lock, tables_only, stop):
    grid, meta = source(lock)
    group = load(HERE/'groups.npz')
    summary = json.loads((HERE/'summary.json').read_bytes())
    assert summary['lock'] == lock
    for col in ['seed', 'keep']:
        same(meta[col], group[col])
    statistics(group, summary)
    print('PAUSE_TABLES', summary['unique'], flush=True)
    if tables_only:
        return
    stats = Counter()
    learned = json.loads((ROOT/'model.json').read_bytes())
    models = load_models()
    for j in range(stop):
        start = perf_counter()
        sl = slice(40*j, 40*j+40)
        buckets = {}
        for suffix in ('', 'T'):
            f, d = [load(HERE/f'{kind}{suffix}_{j:02d}_raw.npz') for kind in 'FD']
            motion(f, d, suffix)
            stopped = d.pop('stop')
            for raw, kind in [(f,'F'), (d,'D')]:
                law = kind+suffix
                for name in meta:
                    same(raw[name], meta[name][sl])
                counts = validate(raw, law, grid)
                stats['nominal_images'] += counts['prefix_images']+counts['expanded_tail_images']
                if kind == 'D':
                    stats['paired_entry_images'] += 40*4
                for p, condition in enumerate('NW'):
                    if p == 0 or kind == 'D':
                        data = raw if p == 0 else dict(raw, entry=stopped)
                        answer = load(HERE/f'{law}_{j:02d}_{condition}.npz')
                        score = recount(data, answer, law, learned, models, stats)
                        if kind == 'D':
                            v = np.diff(answer['prefix'][:, :, 4], axis=2).squeeze(2)
                            if p == 0:
                                old = v
                            else:
                                stats['entry_order_changes'] += int(((old*v).sum(-1) < 0).sum())
                    for key, value in score.items():
                        if (p,key) not in buckets:
                            buckets[p,key] = np.zeros_like(value)
                        buckets[p,key] += value
        for (p,key), v in buckets.items():
            same(v, group[key][:, p, sl])
        print('PAUSE_REVIEW', j, stats['packets'], round(perf_counter()-start, 2), flush=True)
    if stop == 10:
        assert stats['true_paths'] == summary['unique']['paths']
        assert stats['entry_order_changes'] == summary['entry_order_changes']
        assert stats['timing_checks'] == 153600 and stats['packets'] == 307200
        assert stats['answers'] == 3686400 and stats['nominal_images'] == 480000
        dump(HERE/'review.json', dict(manifest=lock, **stats, comparisons=40))
    print('PAUSE_CHECK', dict(stats), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock', required=True)
    p.add_argument('--tables-only', action='store_true')
    p.add_argument('--stop', type=int, default=10, choices=range(1,11))
    args = p.parse_args()
    main(args.lock, args.tables_only, args.stop)
