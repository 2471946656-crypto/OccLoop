"""Portable B45.19b verification from the released group totals. Python + NumPy.
No renderer, previous OccLoop modules, external APIs, training or downloads.
"""
import argparse
import csv
from hashlib import sha256
import io
from math import comb
from pathlib import Path
import numpy as np

GROUPS = '151c21b0301942b4c052c2ed8c4dae79ef1aa99fa18e767443c5db5c0ca88947'
TESTS = '93656df5fd10119bbd9047e41efdc9e7c521b6f2f32a530b7b671bd21b097d88'
HEADS = 'G B H K J T T2 E E6 M6 V Vote Plain Flat Drop Rnet'.split()


def verify_table(table, differences):
    assert len(table) == len(differences) == 38
    favorable = []
    for pos, (test, (metric, name, d)) in enumerate(zip(table, differences, strict=True)):
        assert (test['arm'], test['metric'], test['baseline']) == ('XY'[pos//19], metric, name)
        a, b = int(sum(d > 0)), int(sum(d < 0))
        assert (a, b, 108-a-b) == tuple(int(test[k]) for k in ['wins', 'losses', 'ties'])
        p = min(1., sum(comb(a+b, j) for j in range(min(a, b)+1))*2.**(1-a-b))
        assert p == float(test['p']) and int(test['net20']) == sum(d)
        assert sha256(d.astype('<i8').tobytes()).hexdigest() == test['paired']
        # Draw the same whole groups in smaller batches, no panel-wise resampling.
        rng = np.random.default_rng([451920, pos])
        draw = np.concatenate([d[rng.integers(108, size=(500, 108))].sum(1) for _ in range(40)])
        low, high = np.sort(draw)[[499, 19499]]
        assert (low, high) == (int(test['lower20']), int(test['upper20']))
        positive = p*38 < .05 and a > b and d.sum() > 0 and low > 0
        negative = p*38 < .05 and a < b and d.sum() < 0 and high < 0
        assert test['verdict'] == ('better' if positive else 'worse' if negative else 'unresolved')
        favorable.append(positive)
    return all(favorable[k] for k in (23, 34, 35, 37)) and differences[36][2].sum() >= 0


def check(folder, write):
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    path = folder/'groups.npz'
    data = path.read_bytes()
    table = (folder/'contrasts.csv').read_bytes().replace(b'\r\n', b'\n')
    if sha256(data).hexdigest() != GROUPS or sha256(table).hexdigest() != TESTS:
        raise ValueError('Changed group or comparison data')
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        g = dict(f)
    for block in range(6):
        ids = slice(block*20, block*20+20)
        a, b = [np.random.default_rng([t, 10, block]).permutation(20) for t in (451801, 451802)]
        np.testing.assert_array_equal(g['seed'][ids], 1481200000+100*block+a)
        np.testing.assert_array_equal(g['keep'][ids], b < 18)
    order = np.flatnonzero(g['keep'])
    assert len(order) == 108 and not g['failure'].any()
    diffs = []
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(['arm', 'seed', 'n', *[h+'_wrong20' for h in HEADS], 'J_high_wrong', 'Rnet_high_wrong',
                'LR_n', 'J_flip', 'Rnet_flip', 'F_n', 'J_right', 'Drop_right', 'Rnet_right'])
    for a, arm in enumerate('XY'):
        # Each group is one statistical unit. Collapse only within that group.
        loss, high, flip, correct = [], [], [], []
        for i in order:
            n = g['n'][i, :, a, :, 2].sum()
            assert n == 768
            counts = g['loss'][i, :, a, :, 2].sum((0, 1))
            hw = g['high_wrong'][i, :, a, :, 2].sum((0, 1))[[0, 2]]
            lr, worlds = g['pair'][i, :, :, a].sum((0, 2))
            assert (lr.sum(1) == 20*256).all() and (worlds.sum(1) == 20*128).all()
            change = lr[[4, 15], 1:3].sum(1)
            right = worlds[[4, 14, 15], 0]
            assert not (change%20).any() and not (right%20).any()
            loss.append(counts)
            high.append(20*hw)
            flip.append(change)
            correct.append(right)
            w.writerow([arm, g['seed'][i], n, *counts, *hw, 256, *(change//20), 128, *(right//20)])
        x, h, y, c = [np.array(q, dtype='i8') for q in [loss, high, flip, correct]]
        for k, name in enumerate(HEADS[:-1]):
            diffs.append(('wrong', name, x[:, k]-x[:, -1]))
        diffs.extend([('high_wrong', 'J', h[:, 0]-h[:, 1]), ('LR_flip', 'J', y[:, 0]-y[:, 1]),
                      ('F_both_right', 'J', c[:, 2]-c[:, 0]), ('F_both_right', 'Drop', c[:, 2]-c[:, 1])])
        print(arm, 'errors / 82944', dict(zip(HEADS, (x.sum(0)/20).tolist(), strict=True)))
        print(arm, 'high errors J/Rnet', (h.sum(0)//20).tolist(),
              'LR flips J/Rnet', (y.sum(0)//20).tolist(), 'F both correct J/Drop/Rnet', (c.sum(0)//20).tolist())
    passed = verify_table(list(csv.DictReader(io.StringIO(table.decode('utf-8')))), diffs)
    public = folder/'primary.csv'
    if write and not public.exists():
        with public.open('xb') as f:
            f.write(buf.getvalue().encode('ascii'))
    if public.exists():
        assert public.read_bytes().replace(b'\r\n', b'\n') == buf.getvalue().encode('ascii')
    print('38 comparisons verified. Preregistered primary condition passed:', bool(passed))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', nargs='?', type=Path, default=Path(__file__).resolve().parent/'b45/timing/role')
    ap.add_argument('--write', action='store_true', help='Create missing primary.csv only')
    args = ap.parse_args()
    check(args.folder, args.write)
