"""B45.18 prespecified independent stress panel. Frozen decisions only, no scoring."""
import argparse
from itertools import product
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np
import b4518_camera as camera
import b4518_read as reader
import b4518_schedule as scheduler
from b4518_core import (ROOT, REPO, SIZE, BRIDGE, LAWS, TIMES, SLOTS, require, check, dump,
                        digest, save, load, same, feed)
from b4515h_bank import params
from b4517a_core import api
from b4514_grid import TAPS

DEST = ROOT/'probe'
PANEL = ('N', 'S')
COLUMNS = ('014', '034', 'C', 'Phase', 'Memory', 'Rule')
READOUTS = ('G', 'B', 'P', 'K', 'H', 'T')
N = 400
SHAPE = (SIZE, 2, 2, 8, 2)
FILES = ('b4518_probe.py', 'b4518_challenge.py', 'b45/timing/probe.md')
PLAN = '2485825e3567a4fcd144908a64b2f733567135961ffb6bf104a7aba8a72dd162'
TRAIN = '570be09dc3c03dd20e2bdbb56e7fb3e15ed44295a35551b7c4dd4f02dfa55fef'
ORIGINAL = camera.geometry


def amplitude(seed):
    return np.random.default_rng([451808, int(seed)]).choice([-.1, .1])


def design():
    def order(key):
        return np.stack([np.random.default_rng([key, 3, j]).permutation(20) for j in range(20)])
    s = (1474800000+100*np.arange(20)[:, None]+order(451801)).ravel()
    keep = (order(451802) < 18).ravel()
    flip = np.array([np.random.default_rng([451803, i]).integers(1, 5) for i in s], 'i1')
    assert len(np.unique(s)) == N and keep.sum() == 360
    return dict(seed=s, keep=keep, flip=flip, amplitude=np.array([amplitude(i) for i in s]))


def source():
    assert __debug__ and require('train') == TRAIN and digest(ROOT/'probe.md') == PLAN
    grid = check()
    item = design()
    previous = json.loads((ROOT/'setup.json').read_bytes())['history']
    for tag in ('fit', 'dev', 'test'):
        assert np.intersect1d(grid[tag+'_seed'], item['seed']).size == 0
    for file, record in previous.items():
        assert digest(REPO/file) == record['sha256']
        with np.load(REPO/file) as f:
            for key in record['sizes']:
                assert np.intersect1d(item['seed'], f[key]).size == 0
    return grid, item


def paths(law, j, panel):
    assert law in LAWS and 0 <= j < 10 and panel in PANEL
    return tuple(DEST/f'{law}_{j:02d}_{panel}_{what}.npz' for what in ('raw', 'out'))


def seal():
    _, d = source()
    with np.load(DEST/'design.npz') as bank:
        for key, val in d.items():
            same(bank[key], val)
    files = [DEST/'design.npz', ROOT/'train.json', *(REPO/name for name in FILES)]
    for law, j, panel in product(LAWS, range(10), PANEL):
        files.extend(paths(law, j, panel))
    return {p.relative_to(REPO).as_posix():digest(p) for p in files}


def rotated(points, theta):
    """Rotate the unordered pair about its common center at each of the nine taps."""
    out = points.copy()
    delta = points-points.mean(axis=-2, keepdims=True)
    c, s = np.cos(theta)[..., None]-1, np.sin(theta)[..., None]
    out[..., 0] += c*delta[..., 0]-s*delta[..., 1]
    out[..., 1] += s*delta[..., 0]+c*delta[..., 1]
    return out


def varied(seed, law, base):
    raw, inputs = ORIGINAL(seed, law, base)
    t = TIMES[5:, None]+raw['width'][5:, None]*TAPS/8
    def bend(local):
        x = (local-.03)/.94
        return np.where((x > 0) & (x < 1), np.sin(np.pi*x)**2, 0.)
    offset = raw['parameters'][2]*amplitude(seed)
    early, late = offset*bend(t), offset*bend(t-1)
    turn = late if law[0] == 'F' else early
    angles = np.stack([turn, turn, turn*0, early+late, turn, turn])
    assert not angles[:, (2, 5)].any()
    altered = rotated(inputs, angles)
    same(altered[2], inputs[2])
    same(altered[:, (2, 5)], inputs[:, (2, 5)])
    raw['actual'][:, 5:] = rotated(raw['actual'][:, 5:], turn[None, :, 4])
    return raw, altered


def template(state, centers, stamp, mask):
    """Model-informed geometric comparison. No trained clock score, no actual law, no labels."""
    sign = np.where(state[:, 2] < 0, -1, 1)[:, None]
    angle = scheduler.angle(centers[:, 4:])
    measured = sign*(angle[:, 1:]-angle[:, :1])
    leading = scheduler.wrap(measured[:, 3])+np.pi/2
    inferred = leading/.983
    costs = []
    for law in ('F', 'D'):
        early = law == 'F'
        a, b = (0, .75) if early else (1, 1.25)
        u = inferred.clip(.8, 1.1)
        v = inferred.clip(.65, 1.05)
        t = stamp[5:8][None, :]
        def integral(x):
            return np.minimum(np.maximum(x, 0), .010)**2*50+np.maximum(0., x-.010)
        def displacement(x, y):
            return integral(t-x-.012)-integral(t-y+.022)
        shared = (v[:, None]*integral(t-1.012) if early else
                  u[:, None]*(.983-integral(.988-t)))
        pulse = (np.pi/1.864)*(displacement(a, b)+displacement(b, a+1))
        for side in (1, -1):
            error = scheduler.wrap(measured[:, :3]-shared-side*pulse)
            costs.append(np.sort(error**2, axis=1)[:, :2].sum(1))
    scores = np.stack(costs, axis=1)
    estimate = (np.cos(measured[:, 3]) < 0) ^ ((scores <= scores.min(1, keepdims=True)+1.e-12).argmax(1) % 2 == 0)
    chosen = np.where(mask == 3, estimate, mask == 2)
    return np.repeat(chosen[:, None], 2, axis=1).astype('i1'), scores


def predict(raw, signal, params, learned):
    state, prior, extra = signal
    i, r, m, e, w = np.indices(SHAPE).reshape(5, -1)
    ids = feed(raw['link'], raw['flip'], i, r, m, e, w, SLOTS[BRIDGE[0]])[:, 0]
    x = scheduler.clock_features(state[i, r], prior['center'][i, r, 4], extra['center'][ids])
    dynamic, _ = scheduler.clocks(x, learned['timing'])
    choose = np.column_stack([np.zeros(len(x), 'i1'), np.ones(len(x), 'i1'),
                              (dynamic[:, [6, 5, 1, 3]] == BRIDGE[1]).astype('i1')])
    records = []
    for k in BRIDGE:
        slots = SLOTS[k]
        key = feed(raw['link'], raw['flip'], i, r, m, e, w, slots)
        same(key[:, 0], ids)
        _, rows, inv = np.unique(np.column_stack([i, r, key]), axis=0,
                                 return_inverse=True, return_index=True)
        batches = []
        for offset in range(0, len(rows), 384):
            a = rows[offset:offset+384]
            groups = i[a], r[a]
            batch = reader.packet(raw, prior, extra, slots, groups, key[a])
            stamp = TIMES[slots]
            out = reader.decode(batch, stamp, params)
            moments, anchor = reader.features(state[groups], batch['center'], out.pop('reading'), stamp)
            other, _ = reader.answers(moments, anchor, out['mask'], learned['reader'])
            analytic, cost = template(state[groups], batch['center'], stamp, out['mask'])
            out['cost'] = cost
            out['policies'] = np.concatenate([out['policies'], other, analytic[:, None]], axis=1)
            batches.append(out)
        records.append({key:np.concatenate([a[key] for a in batches])[inv.ravel()] for key in batches[0]})
    data = {key:np.stack([v[key] for v in records], axis=1) for key in records[0]}
    data['choice'] = choose
    return dict(state=state, prefix=prior['center'], tail=extra['center'],
                **{k:v.reshape(*SHAPE, *v.shape[1:]) for k, v in data.items()})


def make():
    base, design = source()
    if (DEST/'bound.json').exists():
        raise FileExistsError('Stress panel is sealed')
    DEST.mkdir(exist_ok=True)
    if not (DEST/'design.npz').exists():
        save(DEST/'design.npz', **design)
    weights = params()
    engine = api()
    learned = json.loads((ROOT/'model.json').read_bytes())
    for law, j in product(LAWS, range(10)):
        portion = {k:v[SIZE*j:SIZE*(j+1)] for k, v in design.items()}
        start = perf_counter()
        blocks = []
        for condition in PANEL:
            a, b = paths(law, j, condition)
            if not a.exists():
                if b.exists():
                    raise FileNotFoundError(a)
                with patch.object(camera, 'geometry', ORIGINAL if condition == 'N' else varied):
                    save(a, **camera.render(portion, law, base))
            raw = load(a)
            for k, v in portion.items():
                same(raw[k], v)
            blocks.append(raw)
        n, s = blocks
        for name in ('white', 'entry', 'hom', 'parameters', 'width', 'jitter', 'polarity', 'ghosts',
                     'envelope', 'beta', 'seed', 'keep', 'flip'):
            same(n[name], s[name])
        same(n['actual'][:, :, [4, 10]], s['actual'][:, :, [4, 10]])
        history = None
        for condition, raw in zip(PANEL, blocks, strict=True):
            _, b = paths(law, j, condition)
            if not b.exists():
                if history is None:
                    signal = scheduler.measure_all(raw, weights[-1][0]['meter'], engine)
                    history = signal[:2]
                else:
                    tail = scheduler.tail_measure(raw['counts'], raw['index'], raw['pixels'],
                                                  raw['length'], raw['hom'])
                    signal = (*history, tail)
                save(b, **predict(raw, signal, weights, learned))
            with np.load(b) as f:
                assert f['policies'].shape == (*SHAPE, 2, len(READOUTS), 2)
                assert np.isin(f['choice'], [0, 1]).all()
        print('STRESS_PREDICTIONS', law, j, round(perf_counter()-start, 2), flush=True)
    dump(DEST/'bound.json', seal())
    print('STRESS_LOCK', digest(DEST/'bound.json'), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['make', 'verify'])
    args = ap.parse_args()
    if args.action == 'make':
        make()
    else:
        assert seal() == json.loads((DEST/'bound.json').read_bytes())
        print('STRESS_LOCK', digest(DEST/'bound.json'))
