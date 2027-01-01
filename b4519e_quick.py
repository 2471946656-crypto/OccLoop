"""B45.19e portable check. Only NumPy, groups.npz, contrasts.csv and this file."""
import argparse
import csv
from hashlib import sha256
import io
from math import comb
from pathlib import Path
import numpy as np

GROUPS = '25490733e53b26b5380dd3fe3aa800bca7c6e517a6e9709293f4557217ec8140'
TESTS = 'fbad7d9d579506ee397686abbb3752fd2d4e113e91149d761a760bf02450e2cb'
HEAD = 'G B H K J T T2 E E6 M6 V Vote Plain Flat Drop Rnet D Mix M8 Fixed Cap Diag Solo NoRef NoCo Blind Joint'.split()
CLOCK = '014 034 I Z D6 A6 Mean Peak Gap Pair Pooled Open Shield'.split()
PANEL = {'FD':[0, 1, 2, 3], 'FN':[0, 1, 4, 5], 'FK':[0, 1, 6, 7]}


def check(folder):
    b = (folder/'groups.npz').read_bytes()
    c = (folder/'contrasts.csv').read_bytes().replace(b'\r\n', b'\n')
    if not __debug__ or sha256(b).hexdigest() != GROUPS or sha256(c).hexdigest() != TESTS:
        raise ValueError('Use the published data with assertions enabled')
    with np.load(io.BytesIO(b), allow_pickle=False) as f:
        seed, use, fail = f['seed'], f['keep'], f['failure']
        count = f['score'][use].astype('i8')
        assert (f['n'].sum((2, 3)) == 512).all()
        assert (f['score'] >= 20*f['bounds'][:, :, :, 3:4]).all()
        assert np.array_equal(f['score'][:, :, 3:4]-f['score'], f['recover']-f['damage'])
    assert count.shape == (144, 8, 13, 27)
    for j, ids in enumerate(np.arange(160).reshape(-1, 20)):
        assert np.array_equal(seed[ids], 1485200000+100*j+
                              np.random.default_rng([451801, 15, j]).permutation(20))
        assert np.array_equal(use[ids], np.random.default_rng([451802, 15, j]).permutation(20) < 18)
    by = {k:count[:, ids].sum(1) for k, ids in PANEL.items()}
    by['Macro'] = sum(by.values())
    for k, name in enumerate(CLOCK):
        errors = by['Macro'][:, k, -1].sum()/60
        print(f'{name:7}  {errors:10.3f}  {errors/294912:.5%}')
    def values(name, label):
        t, h = name.split('-')
        return by[label][:, CLOCK.index(t), HEAD.index(h)]
    rows = list(csv.DictReader(io.StringIO(c.decode())))
    assert len(rows) == 36
    better, net = [], []
    for j, r in enumerate(rows):
        d = values(r['reference'], r['subset'])-values(r['method'], r['subset'])
        a, b = int((d > 0).sum()), int((d < 0).sum())
        p = min(1., sum(comb(a+b, i) for i in range(1+min(a, b)))*2.**(1-a-b))
        assert float(r['p']) == p and int(r['net']) == d.sum()
        assert [int(r[x]) for x in ('wins', 'losses', 'ties')] == [a, b, 144-a-b]
        assert sha256(d.astype('<i8').tobytes()).hexdigest() == r['paired']
        rng = np.random.default_rng([451940, j])
        samples = np.zeros(20000, 'i8')
        for shard in range(4):
            indices = rng.integers(0, 36, (20000, 36))+shard*36
            samples += d[indices].sum(1)
        lo, hi = np.sort(samples)[[499, 19499]]
        assert (int(r['low']), int(r['high'])) == (lo, hi)
        sign = 'unresolved'
        if p < .05/36 and a > b and min(lo, d.sum()) > 0:
            sign = 'better'
        if p < .05/36 and a < b and max(hi, d.sum()) < 0:
            sign = 'worse'
        assert sign == r['verdict']
        better.append(sign == 'better')
        net.append(d.sum())
    increase = (count[:, :, -1, -1]-count[:, :, 3, -1]).sum(0).reshape(4, 2).sum(1)
    primary = (not fail.any() and all(better[2:4]) and min(net[10:16]) >= 0
               and bool((increase[1:] <= 20*144).all()))
    strong = primary and all(better[4:8]+better[18:24])
    print('F D N K excess over Z', (increase/20).tolist())
    print('RISK_QUICK', len(seed), use.sum(), len(rows), 'primary', primary,
          'stronger', strong, 'attribution', strong and all(better[8:10]), 'failures', fail.sum())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path, help='Directory with groups.npz and contrasts.csv')
    check(ap.parse_args().folder)
