"""Construct the hidden-fault witnesses from independently received streams."""
import argparse
from collections import Counter
from itertools import product
import numpy as np

from b4518_core import TIMES, digest, load, save, dump, same
from b4518d_eyes import MENU
from b4518x_design import HERE, SHAPE, paths, ledger
from b4518x_live import Geometric


def sample(raw, out, i, r, m, left, right, w):
    row = np.ravel_multi_index((i, r, m, 0, left, right, w), SHAPE)
    k = int(out['choice'][row, 6])
    steps = MENU[k]
    width, pol = raw['width'][i, steps], raw['polarity'][i, steps]
    images = np.zeros((9, 2, 19200), 'u1')
    images[:4] = raw['white'][i].reshape(4, 2, -1)
    images[4] = raw.get('stop', raw['entry'])[i, r].reshape(2, -1)
    edges = np.r_[0, raw['counts'].ravel().cumsum(dtype='i8')]
    for j, t in enumerate(steps[5:]):
        for eye, window in enumerate([left, right]):
            inv = int(m != 0 and raw['flip'][i] == j+1)
            source = 1-w if t == [5, 6, 8, 9][window] else w
            idx = int(raw['link'][i, r, inv, source, t-5])
            plane = 2*idx+eye
            s = slice(edges[plane], edges[plane+1])
            images[j+5, eye, raw['index'][s]] = raw['pixels'][s]
    obs = dict(gray=images.reshape(9, 2, 120, 160), hom=raw['hom'][i], times=TIMES[steps],
               width=width, polarity=pol)
    z = raw['actual'][i, w, [4, 10]]
    xy = np.stack([out['prefix'][i, r, 4], out['tail'][out['lookup'][k, row, -1]]])
    sign = ((z[:, 1]-z[:, 0])*(xy[:, 1]-xy[:, 0])).sum(1)
    assert not (sign == 0).any()
    truth = int((sign[0] < 0) ^ (sign[1] < 0))
    return obs, int(row), k, truth


def check_one(obs, row, clock, out):
    agent = Geometric(obs['hom'])
    for j, v in enumerate(zip(obs['gray'], obs['width'], obs['polarity'], obs['times'], strict=True)):
        assert v[-1] == agent.expected_seconds
        value = agent.push(*v)
        if j == 5:
            phase = value
            assert value['clock'] == ['014', '034'][clock]
            same(value['remaining_seconds'], obs['times'][6:])
        elif j < 8:
            assert value is None
    assert value.seconds == obs['times'][5+out['address'][row, clock]]
    assert sum(1 << j for j in value.candidates) == out['mask'][row, clock]
    assert value.alarm == out['alarm'][row, clock]
    for bit in [0, 1]:
        answer = value.resolve(bit)
        for n, tag in enumerate('HKJ'):
            assert answer['forced'][tag] == out['policies'][row, clock, 2+n, bit]
    return phase, answer


def main(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    import json
    assert ledger() == json.loads((HERE/'bound.json').read_bytes())
    totals = Counter()
    exhibits = {}
    for j, law in product(range(10), ('F', 'D', 'FT', 'DT')):
        raw, out = (load(p) for p in paths(law, j))
        a, b = (0, 1) if law.startswith('F') else (2, 3)
        for i, seed in enumerate(raw['seed']):
            # One fixed rig and execution per group and law. Verify S and A.
            r, mode = np.random.default_rng([451821, seed]).integers(2, size=2)
            for panel, l0, h0, l1, h1 in [('S', a, a, b, b), ('A', a, b, b, a)]:
                x, y = [sample(raw, out, i, r, mode, l, h, w)
                           for l, h, w in [(l0, h0, 0), (l1, h1, 1)]]
                for key in x[0]:
                    same(x[0][key], y[0][key])
                assert x[3] != y[3] and x[2] == y[2]
                slot = x[2]
                for k in ('policies', 'mask', 'address', 'alarm'):
                    same(out[k][x[1], slot], out[k][y[1], slot])
                totals[panel+'_witnesses'] += 1
                if law == 'F' and raw['keep'][i] and panel not in exhibits:
                    dest = HERE/f'example_{panel}.npz'
                    if not dest.exists():
                        save(dest, **x[0])
                    for key, value in load(dest).items():
                        same(value, x[0][key])
                    request, result = check_one(*x[:3], out)
                    exhibits[panel] = dict(file=dest.name, hash=digest(dest), law=law, seed=int(seed),
                            rig=int(r), mode=int(mode), rows=[x[1], y[1]], truth=[x[3], y[3]],
                            windows=[[l0, h0], [l1, h1]], request=request, result=result)
            if law == ['F', 'D', 'FT', 'DT'][i % 4]:
                rng = np.random.default_rng([451822, seed])
                l, h, w = [int(rng.integers(t)) for t in (4, 4, 2)]
                chosen = sample(raw, out, i, r, mode, l, h, w)
                check_one(*chosen[:3], out)
                totals['live'] += 1
                totals['live_late'] += chosen[2]
        print('X_RECEIVE', j, law, totals['live'], flush=True)
    assert totals['live'] == 400 and totals['A_witnesses'] == totals['S_witnesses'] == 1600
    dump(HERE/'witness.json', dict(lock=lock, examples=exhibits, checks=dict(totals)))
    print('X_WITNESSES', dict(totals))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
