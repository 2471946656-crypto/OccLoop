"""Read-only review of public B45.15a observations and decisions. Only NumPy."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent / 'b45' / 'polarity'
PIN = 'e28f435a44295d30bb6d5e1c82886ffb3a9e84e5298adab4a43024a379734e79'


def mirrors(f, group):
    """Examine all timestamps of one carrier directly as lossless sparse bytes."""
    # execution × world × window × camera
    count = f['counts'][group]
    start = int(f['counts'][:group].sum())
    out = np.zeros((count.size, 19200), dtype='u1')
    s = slice(start, start + int(count.sum()))
    out[np.repeat(np.arange(count.size), count.ravel()), f['index'][s]] = f['pixels'][s]
    view = out.reshape(2, 2, 9, 2, 19200)
    assert np.count_nonzero(out) == count.sum()
    assert np.array_equal(view[0, :, :5], view[1, :, :5])
    assert np.array_equal(view[0, 0], view[1, 1])
    assert np.array_equal(view[1, 0], view[0, 1])
    # Each of four post-entry slots has two distinct readings across the pair.
    assert np.all((view[0, 0, 5:] != view[0, 1, 5:]).any((1, 2)))


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    src = (ROOT / 'results.json').read_bytes()
    assert sha256(src).hexdigest() == PIN
    report = json.loads(src)
    for item, digest in report['sha256'].items():
        assert sha256((ROOT / item).read_bytes()).hexdigest() == digest
    print('Verified original score file and', len(report['sha256']), 'data files')
    table = {}
    with np.load(ROOT / 'design.npz') as f:
        design = dict(f)
    total = np.zeros(4, int)
    groups = 0
    for law in 'TQRJL':
        pair = law in 'TQ'
        keys = design[law + '_patterns']
        one = np.array([int(k).bit_count() == 1 for k in keys])
        two = np.array([int(k).bit_count() == 2 for k in keys])
        keep = design[law + '_keep']
        assert np.all(keep.reshape(32, 20).sum(1) == 18) and one.sum() == 4
        with np.load(ROOT / (law + '.npz')) as d:
            assert np.array_equal(d['keep'], keep)
            assert np.array_equal(d['seed'], design[law + '_seed'])
            assert d['available'].all() and not d['bad_input'].any()
            ans, y = d['answers'], d['truth']
            assert np.isin(ans, [0, 1]).all() and np.isin(y, [0, 1]).all()
            e = (ans != y[..., None])[keep]
            table[law] = e[:, one].sum((0, 1, 2))
            for j, method in enumerate(report['methods']):
                assert table[law][j] == report['scores'][law]['release']['counts']['1']['errors'][method]
            ok = ((d['cuts'][keep] & 3) == 0)
            mask = ok[..., ::2].any(-1).astype(int) + 2 * ok[..., 1::2].any(-1)
            ref = d['true_paths'][keep]
            assert np.array_equal(mask, d['mask'][keep])
            assert (mask & (1 << y[keep])).all() and not (ref & ~ok).any()
            total += [mask.size, (mask != 3).sum(), (mask == 3).sum(), ref.sum()]
            if pair:
                assert np.array_equal(keys, np.arange(16))
                assert np.all(y[:, :, 0] + y[:, ::-1, 1] == 1)
                assert np.array_equal(ans[:, :, 0], ans[:, ::-1, 1])
                assert np.all(e[:, two].sum((1, 2)) == 6)
                groups += len(y)
        if pair:
            for j in range(8):
                with np.load(ROOT / 'bank' / f'{law}_{j:02d}.npz') as raw:
                    f = {k: raw[k] for k in ('index', 'pixels', 'counts', 'seed')}
                assert np.array_equal(f['seed'], design[law + '_seed'][80*j:80*j+80])
                for i in range(80):
                    mirrors(f, i)
    print(groups, 'mirror carriers verified from image bytes. Minimum collision radius: 2.')
    print('Errors with one silent reversal')
    print('method                     T      Q     TQ      R      J      L')
    for j, name in enumerate(report['methods']):
        t, q, r, u, l = (int(table[law][j]) for law in 'TQRJL')
        print(f'{name:21s}', *(f'{x:6d}' for x in (t, q, t+q, r, u, l)))
    print('Checked, unique correct, ambiguous, truth-compatible paths:', *total)
    print('No false exclusions. 2 flips: all methods wrong on 6 of 12 decisions per mirror group.')


if __name__ == '__main__':
    main()
