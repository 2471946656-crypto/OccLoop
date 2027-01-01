"""Portable B45.19c reanalysis of the 28 preregistered comparisons. Requires only NumPy."""
import argparse
import csv
from hashlib import sha256
import io
from math import comb
from pathlib import Path
import numpy as np

GROUPS = '9043a18a78ae5d17abf58cf705fc13aa219909bff5777545788e2665e762e834'
TESTS = 'abf646401e65da210a4f129e85e18591d7efb95162d73a724c52947a3687147c'
HEAD = 'G B H K J T T2 E E6 M6 V Vote Plain Flat Drop Rnet D Mix'.split()
CLOCK = '014 034 I Z D6 A6'.split()


def group_data(folder):
    if not __debug__:
        raise ValueError('Assertions required')
    b = (folder/'groups.npz').read_bytes()
    c = (folder/'contrasts.csv').read_bytes().replace(b'\r\n', b'\n')
    if sha256(b).hexdigest() != GROUPS or sha256(c).hexdigest() != TESTS:
        raise ValueError('Changed results')
    with np.load(io.BytesIO(b), allow_pickle=False) as f:
        g = dict(f)
    ids = np.arange(120).reshape(6, 20)
    for j, slots in enumerate(ids):
        a = np.random.default_rng([451801, 11, j]).permutation(20)
        b = np.random.default_rng([451802, 11, j]).permutation(20)
        np.testing.assert_array_equal(g['seed'][slots], 1482200000+100*j+a)
        np.testing.assert_array_equal(g['keep'][slots], b < 18)
    np.testing.assert_array_equal(g['flip'], [np.random.default_rng([451803, k]).integers(1, 5)
                                              for k in g['seed']])
    n = g['n'][g['keep']].sum((1, 2, 3))
    assert n.shape == (108, 6) and (n == 3072).all()
    np.testing.assert_array_equal(g['layer_loss'].sum(-2), g['loss'][..., [10, 15, 16, 17]])
    return g, list(csv.DictReader(io.StringIO(c.decode('utf8'))))


def reconstruct(g):
    """Use one-group sums to keep every cell from the same seed together."""
    rows = []
    summaries = io.StringIO()
    writer = csv.writer(summaries, lineterminator='\n')
    writer.writerow(['seed', 'clock', 'n', 'late', 'clash_floor', 'double_fault_rows',
                     'phase_miss', *[h+'_wrong20' for h in HEAD]])
    for i in np.flatnonzero(g['keep']):
        v = g['loss'][i].sum((0, 1, 2), dtype='i8')
        oo = g['loss'][i, :, 0].sum((0, 1), dtype='i8')
        parts = g['layer_loss'][i, :, :, :, 2].sum((0, 1, 2), dtype='i8')
        bound = g['bounds'][i].sum(0, dtype='i8')
        number = g['n'][i].sum((0, 1, 2))
        late = g['late'][i].sum((0, 1, 2))
        assert np.all(v >= 20*bound[:, 3:4])
        for t, k in enumerate(CLOCK):
            writer.writerow([g['seed'][i], k, number[t], late[t], *bound[t, 3:], *v[t]])
        results = {}
        def insert(pair, diff, condition='All', metric='error'):
            results[(*pair.split(), condition, metric)] = diff
        for h in ['G', 'B', 'J', 'T2', 'M6', 'V', 'D', 'Rnet']:
            insert('I-Mix I-'+h, v[2, HEAD.index(h)]-v[2, 17])
        for h in ('V', 'D'):
            insert('I-Mix I-'+h, oo[2, HEAD.index(h)]-oo[2, 17], 'OO')
        insert('I-Rnet I-V', parts[1, 0]-parts[1, 1], 'Single', 'contribution')
        insert('I-Rnet I-V', parts[2, 0]-parts[2, 1], 'Conflict', 'contribution')
        for k in ['I', 'D6', '014', '034']:
            insert('A6 '+k, 20*(bound[CLOCK.index(k), 3]-bound[5, 3]), metric='pixel_floor')
        for comp in 'I-V D6-V 014-V 034-V A6-G A6-B A6-M6 A6-Rnet I-G I-B'.split():
            t, h = comp.split('-')
            insert('A6-V '+comp, v[CLOCK.index(t), HEAD.index(h)]-v[5, 10])
        insert('A6-Rnet I-Rnet', v[2, 15]-v[5, 15])
        insert('A6-Mix I-Mix', v[2, 17]-v[5, 17])
        rows.append(results)
    return {key:np.array([row[key] for row in rows], '<i8') for key in rows[0]}, summaries.getvalue()


def run(folder, write):
    g, table = group_data(folder)
    samples, content = reconstruct(g)
    assert len(samples) == len(table) == 28
    good = []
    for j, (key, d) in enumerate(samples.items()):
        test = table[j]
        assert j == int(test['index'])
        assert tuple(test[k] for k in ['candidate', 'reference', 'sample', 'metric']) == key
        assert sha256(d.tobytes()).hexdigest() == test['paired']
        n = int(test['denominator'])
        assert n == (82944 if key[2] == 'OO' else 331776)
        a, b = [int((np.sign(d) == t).sum()) for t in [1, -1]]
        assert (a, b, len(d)-a-b) == tuple(int(test[k]) for k in ('wins', 'losses', 'ties'))
        tail = sum(comb(a+b, r) for r in range(a+b+1) if abs(a+b-2*r) >= abs(a-b))
        prob = tail/2**(a+b)
        assert prob == float(test['p']) and sum(d) == int(test['net20'])
        rng = np.random.default_rng([451921, j])
        draws = rng.integers(0, 108, (20000, 108))+108*np.arange(20000)[:, None]
        weights = np.bincount(draws.ravel(), minlength=2160000).reshape(20000, 108)
        lo, hi = np.partition(weights@d, (499, 19499))[[499, 19499]]
        assert (lo, hi) == (int(test['lower20']), int(test['upper20']))
        for label, x in [('gain', d.sum()), ('lower', lo), ('upper', hi)]:
            assert abs(float(test[label+'_pp'])-x/20/n*100) < 1.e-12
        plus = prob*28 < .05 and a > b and d.sum() > 0 and lo > 0
        minus = prob*28 < .05 and b > a and d.sum() < 0 and hi < 0
        assert test['verdict'] == ('better' if plus else 'worse' if minus else 'unresolved')
        good.append(bool(plus))
        if j in (5, 6, 8, 9, 12, 13, 16, 17, 20, 21, 26, 27):
            print(j, *key, 'saved', d.sum()/20, 'W/L/T', a, b, len(d)-a-b, test['verdict'])
    if write:
        path = folder/'primary.csv'
        text = content.encode()
        if not path.exists():
            with path.open('xb') as f:
                f.write(text)
        assert path.read_bytes().replace(b'\r\n', b'\n') == text
    clean = not g['failure'].any()
    print('TRUST_QUICK', len(g['seed']), sum(g['keep']), len(table),
          'reader', clean and good[5] and good[6], 'timing', clean and good[12] and good[16],
          'vs_D6', clean and good[13] and good[17])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', nargs='?', type=Path,
                    default=Path(__file__).resolve().parent/'b45/timing/trust')
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()
    run(args.folder, args.write)
