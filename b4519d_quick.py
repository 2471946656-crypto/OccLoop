"""Portable B45.19d reanalysis of the 26 preregistered comparisons. Requires only NumPy."""
import argparse
import csv
from hashlib import sha256
import io
from math import comb
from pathlib import Path
import numpy as np

GROUPS = '0e5af1a3ab09c527b3a3436e87c39a52c08a3f0bb51ebce05349f0f1047a513f'
TESTS = '1a7a6ba7bbc5232d3e45849485796c463c78cff3da782be19ac2ceb9c9dbbb15'
HEAD = 'G B H K J T T2 E E6 M6 V Vote Plain Flat Drop Rnet D Mix M8 Fixed Cap Diag Solo NoRef NoCo Blind Joint'.split()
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
    for j, slots in enumerate(np.arange(80).reshape(4, 20)):
        codes = np.random.default_rng([451801, 12, j]).permutation(20)+1483200000+100*j
        allowed = np.random.default_rng([451802, 12, j]).permutation(20) < 18
        np.testing.assert_array_equal(g['seed'][slots], codes)
        np.testing.assert_array_equal(g['keep'][slots], allowed)
        short = np.random.default_rng([451804, 12, j]).permutation(slots[allowed])[:9]
        np.testing.assert_array_equal(slots[g['short'][slots]], np.sort(np.r_[short, slots[~allowed][0]]))
    np.testing.assert_array_equal(g['flip'], [np.random.default_rng([451803, k]).integers(1, 5)
                                              for k in g['seed']])
    assert len(set(g['seed'])) == 80
    n = g['n'][g['keep']].sum((1, 2, 3))
    assert n.shape == (72, 6) and (n == 4096).all()
    np.testing.assert_array_equal(g['layer_loss'].sum(-2), g['loss'][..., [10, 15, 16, 17]])
    np.testing.assert_array_equal(g['loss'], g['perfect']*19+g['inverted'])
    np.testing.assert_array_equal(g['loss'][..., 10:11]-g['loss'], g['saved']-g['lost'])
    np.testing.assert_array_equal(g['gate'], g['layer_n'][..., 2])
    diff = g['loss']-g['inside']
    assert (diff[..., 19:] == diff[..., 10:11]).all()
    return g, list(csv.DictReader(io.StringIO(c.decode('utf8'))))


def reconstruct(g):
    """Use one-group sums to keep all of a seed's counterfactuals together."""
    rows = []
    summaries = io.StringIO()
    writer = csv.writer(summaries, lineterminator='\n')
    writer.writerow(['seed', 'short', 'clock', 'n', 'late', 'conflicts', 'floor',
                     'double_fault_rows', 'phase_miss', 'rescued20', 'damaged20',
                     *[h+'_wrong20' for h in HEAD]])
    for i in np.flatnonzero(g['keep']):
        costs = g['loss'][i].sum((1, 2), dtype='i8')
        v = costs.sum(0)
        parts = g['inside'][i].sum((0, 1, 2), dtype='i8')
        bound = g['bounds'][i].sum(0, dtype='i8')
        number, late, gate = (g[h][i].sum((0, 1, 2)) for h in ['n', 'late', 'gate'])
        fixed, harm = (g[h][i, ..., -1].sum((0, 1, 2)) for h in ['saved', 'lost'])
        assert np.all(v >= 20*bound[:, 3:4])
        for t, k in enumerate(CLOCK):
            writer.writerow([g['seed'][i], int(g['short'][i]), k, number[t], late[t],
                             gate[t], *bound[t, 3:], fixed[t], harm[t], *v[t]])
        results = {}
        def add(other, array=v, metric='loss', cond='All'):
            results['A6-Joint', 'A6-'+other, cond, metric] = array[5, HEAD.index(other)]-array[5, -1]
        for h in 'G B T2 E M6 Rnet V M8 Fixed Cap Diag Solo NoRef NoCo Blind'.split():
            add(h)
        for h in ['M6', 'M8', 'Rnet']:
            add(h, parts, 'inside')
        for name, a in [('Independent', costs[:4]), ('Common', costs[4:])]:
            add('V', a.sum(0), cond=name)
        for name in ['Original', 'Short']:
            results['A6-Joint', 'A6-V', name, 'loss'] = (
                v[5, 10]-v[5, -1] if (name == 'Short') == g['short'][i] else None)
        for name, a in [('Independent', costs[:4]), ('Common', costs[4:])]:
            add('Solo', a.sum(0), cond=name)
        for h in ('Joint', 'V'):
            j = HEAD.index(h)
            results['A6-'+h, 'I-'+h, 'All', 'loss'] = v[2, j]-v[5, j]
        rows.append(results)
    return {key:np.array([r[key] for r in rows if r[key] is not None], '<i8')
            for key in rows[0]}, summaries.getvalue()


def run(folder, write):
    g, table = group_data(folder)
    samples, content = reconstruct(g)
    assert len(samples) == len(table) == 26
    good = []
    for j, (key, d) in enumerate(samples.items()):
        test = table[j]
        assert j == int(test['index'])
        assert tuple(test[k] for k in ['method', 'reference', 'subset', 'metric']) == key
        assert sha256(d.tobytes()).hexdigest() == test['paired']
        n = int(test['n'])
        assert n == (294912 if key[2] == 'All' else 147456)
        size = 36 if key[2] in ['Short', 'Original'] else 72
        assert size == len(d) == int(test['groups'])
        a, b = [int((np.sign(d) == t).sum()) for t in [1, -1]]
        assert (a, b, len(d)-a-b) == tuple(int(test[k]) for k in ('wins', 'losses', 'ties'))
        tail = sum(comb(a+b, r) for r in range(a+b+1) if abs(a+b-2*r) >= abs(a-b))
        prob = tail/2**(a+b)
        assert prob == float(test['p']) and sum(d) == int(test['net20'])
        rng = np.random.default_rng([451930, j])
        draws = rng.integers(0, size, (20000, size))+size*np.arange(20000)[:, None]
        weights = np.bincount(draws.ravel(), minlength=20000*size).reshape(20000, size)
        lo, hi = np.partition(weights@d, (499, 19499))[[499, 19499]]
        assert (lo, hi) == (int(test['low20']), int(test['high20']))
        for label, x in [('gain', d.sum()), ('low', lo), ('high', hi)]:
            assert abs(float(test[label+'_pp'])-x/20/n*100) < 1.e-12
        plus = prob*26 < .05 and a > b and d.sum() > 0 and lo > 0
        minus = prob*26 < .05 and b > a and d.sum() < 0 and hi < 0
        assert test['verdict'] == ('better' if plus else 'worse' if minus else 'unresolved')
        good.append(bool(plus))
        if j in (0, 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 24, 25):
            print(j, *key, 'saved', d.sum()/20, 'W/L/T', a, b, len(d)-a-b, test['verdict'])
    if write:
        path = folder/'primary.csv'
        text = content.encode()
        if not path.exists():
            with path.open('xb') as f:
                f.write(text)
        assert path.read_bytes().replace(b'\r\n', b'\n') == text
    passed = not g['failure'].any() and good[6]
    print('JOINT_QUICK', len(g['seed']), sum(g['keep']), len(table), 'primary', passed,
          'stronger', passed and all(good[j] for j in (7, 8, 9, 11)), 'anchor', good[12])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', nargs='?', type=Path,
                    default=Path(__file__).resolve().parent/'b45/timing/joint')
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()
    run(args.folder, args.write)
