"""Read-only B45.15b verification from the published tables. NumPy only."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / 'b45' / 'readback'
SOURCE = 'ecae40b447876912a3996c40ea7c3c7943a9fdec03b0d89f5bf16fb45800ce3e'
COMPARISONS = ['ignore', 'fixed_075', 'fixed_100', 'fixed_125', 'fixed_200',
               'root', 'median', 'root_vote', 'peak', 'repair']


def read(name, expected):
    data = (ROOT / name).read_bytes()
    assert sha256(data).hexdigest() == expected, name
    return json.loads(data)


def intervals(delta, seed):
    """Replay the descriptive bootstrap of expected percentage-point gains."""
    r = np.random.default_rng([451408, seed])
    sample = np.zeros(20000)
    for d in delta.reshape(2, 576):
        outcomes, counts = np.unique(d, return_counts=True)
        weights = r.multinomial(576, counts / 576, size=len(sample))
        sample += (weights * outcomes).sum(1)
    return np.quantile(sample * 90 / 13824, [.025, .975])


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    result = read('results.json', SOURCE)
    lock = read('bound.json', result['bound'])
    files = {**lock['sha256'], **result['labels']}
    assert len(files) == 51
    for name, expected in files.items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    methods = result['methods']
    assert methods == lock['methods'] and methods[:11] == ['query', *COMPARISONS]
    counts = np.zeros(4, dtype=int)
    primary = []
    with np.load(ROOT / 'design.npz') as design:
        for law in 'TQRJL':
            with np.load(ROOT / f'{law}_potential.npz') as table, np.load(
                    ROOT / f'{law}_labels.npz') as labels:
                keep = design[law + '_keep']
                np.testing.assert_array_equal(labels['keep'], keep)
                np.testing.assert_array_equal(labels['seed'], design[law + '_seed'])
                assert (keep.reshape(32, 20).sum(1) == 18).all()
                patterns = design[law + '_patterns']
                y = labels['truth'][keep]
                addr, pred = table['address'][keep], table['potential'][keep]
                assert np.isin(addr, range(4)).all()
                assert np.isin(pred, [0, 1]).all() and np.isin(y, [0, 1]).all()
                reply = (patterns[None, :, None, None] >> addr) % 2
                np.testing.assert_array_equal(reply, labels['reply'][keep])
                choices = np.where(reply[..., None] == 0, pred, pred[..., ::-1])
                np.testing.assert_array_equal(choices, labels['decisions'][keep])
                errors = choices != y[..., None, None]
                k = np.array([int(p).bit_count() for p in patterns])
                if law in 'TQ':
                    np.testing.assert_array_equal(addr, addr[:, ::-1, ::-1])
                    np.testing.assert_array_equal(pred, pred[:, ::-1, ::-1])
                    assert (y + y[:, ::-1, ::-1] == 1).all()
                    assert (reply + reply[:, ::-1, ::-1] == 1).all()
                    primary.append(errors[:, k == 2].reshape(576, 12, len(methods), 2))
                paths = (table['cuts'][keep] & 3) == 0
                ref = labels['true_paths'][keep]
                assert ref.any(-1).all() and not (ref & ~paths).any()
                assert table['available'][keep].all() and not labels['bad_input'][keep].any()
                mask = paths[..., ::2].any(-1).astype(int) + 2 * paths[..., 1::2].any(-1)
                np.testing.assert_array_equal(mask, table['mask'][keep])
                assert ((mask & (1 << y)) != 0).all()
                counts += [y.size, (mask != 3).sum(), (mask == 3).sum(), ref.sum()]
                for flips in np.unique(k):
                    u = errors[:, k == flips].sum((0, 1, 2))
                    entry = result['scores'][law]['release']['flips'][str(flips)]
                    for j, method in enumerate(methods):
                        record = entry['methods'][method]
                        assert list(u[j]) == [record['honest'], record['inverted']]
                        assert u[j] @ [19, 1] == record['units20']
    err = np.concatenate(primary).sum(1)
    assert (err.sum(-1) == 12).all()
    print('Released decisions, single, ambiguous, compatible paths:', *counts)
    print('Two reversals, 1152 groups, 13824 decisions at 5% bit noise')
    for j, name in enumerate(methods):
        honest, inverted = err[:, j].sum(0)
        units = 19 * honest + inverted
        assert units == result['endpoint']['methods'][name]['units20']
        print(f'{name:10s} {honest:5d} honest, {inverted:5d} inverted, {units*5/13824:8.4f}%')
        if name in COMPARISONS:
            d = err[:, j, 0] - err[:, 0, 0]
            lohi = intervals(d, 15200 + COMPARISONS.index(name))
            np.testing.assert_allclose(lohi, result['contrasts'][name]['ci_points'], atol=1e-12, rtol=0)
    print('Verified file digests, common cohorts, both replies, candidate sets and ten intervals.')


if __name__ == '__main__':
    main()
