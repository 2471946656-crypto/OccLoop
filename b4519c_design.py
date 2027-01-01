"""B45.19c. Seal twin-eye interventions and all readouts before computing any error."""
import argparse
from functools import partial
from itertools import product
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np

from b4518_core import ROOT, REPO, digest, save, load, dump, same
import b4519_motion as old
import b4519b_design as prev
from b4519b_reader import angles
from b4519c_motion import LAWS, ARMS, render, assign
from b4519c_policy import clocks, combine

HERE = ROOT/'trust'
PLAN = 'b200c0356b8515d85515a2afe3eddff1fa6603034217ef767ad22fb930e27c26'
PRIOR = 'd4bdcd9c1ff198932034db4e9104aa30eb6a964598d56330a5fdc955a13f22df'
SHARDS = 3
CASE, ROWS = prev.CASE, prev.ROWS
HEADS = [*prev.HEADS, 'D', 'Mix']
CLOCKS = ['014', '034', 'I', 'Z', 'D6', 'A6']


def design():
    if not __debug__ or digest(HERE/'plan.md') != PLAN or digest(prev.HERE/'bound.json') != PRIOR:
        raise ValueError('Fixed preregistration and previous manifest required')
    for name, h in json.loads((prev.HERE/'bound.json').read_bytes()).items():
        if name.endswith(('.py', '.md', '.json', 'design.npz')):
            assert digest(REPO/name) == h, name
    spec = prev.parameters()
    grid, last = prev.design()
    def order(tag):
        return np.stack([np.random.default_rng([tag, 11, j]).permutation(20) for j in range(6)])
    seed = (1482200000+100*np.arange(6)[:, None]+order(451801)).ravel()
    keep = (order(451802) < 18).ravel()
    flip = np.array([np.random.default_rng([451803, x]).integers(1, 5) for x in seed], 'i1')
    past = [grid[k+'_seed'] for k in ('fit', 'dev', 'test')]
    past.extend(load(ROOT/d/'design.npz')['seed'] for d in
                ('probe', 'repair', 'pause', 'dual', 'exchange', 'risk', 'role'))
    same(past[-1], last['seed'])
    assert keep.sum() == 108 and (keep.reshape(6, 20).sum(1) == 18).all()
    assert len(np.unique(np.r_[*past, seed])) == 4120
    for name in json.loads((ROOT/'setup.json').read_bytes())['history']:
        with np.load(REPO/name, allow_pickle=False) as f:
            for key in f.files:
                if 'seed' in key.lower():
                    assert not np.isin(seed, f[key]).any()
    return grid, dict(seed=seed, keep=keep, flip=flip), spec


def frozen(raw, block, nets, spec):
    with patch.object(old, 'assign', partial(assign, block)):
        out = prev.predict(raw, *nets)
    out.update(prev.extras(out, spec))
    i, rig = CASE[:2]
    speed = out['state'][i, rig, 2]
    start = out['prefix'][i, rig, 4]
    sixth = out['each'][out['lookup'][0, :, 0]]
    choice, score = clocks(speed, start, sixth)
    out['timings'] = np.column_stack([out['choice'][:, [0, 1, 11, 7]], choice])
    out['likelihood'] = score
    total, status = [], []
    for k in (0, 1):
        index = out['lookup'][k]
        end = out['tail'][index[:, 3]]
        eyes = out['each'][index[:, :3]]
        x, _ = angles(speed, start, end, eyes, bool(k))
        added, layer = combine(x, bool(k), out['mask'][:, k], out['extra'][:, k, 2:],
                               out['stages'][:, k])
        total.append(added)
        status.append(layer)
    out['added'] = np.stack(total, 1)
    out['layer'] = np.stack(status, 1)
    return out


def paths(law, j):
    assert law in LAWS and 0 <= j < SHARDS
    return tuple(HERE/f'{law}_{j:02d}_{t}.npz' for t in ['raw', 'same', 'cross'])


def ledger():
    files = [HERE/'plan.md', HERE/'design.npz', prev.HERE/'bound.json', prev.HERE/'trained.json',
             REPO/'test_b4519c_trust.py',
             *[REPO/f'b4519c_{t}.py' for t in ['policy', 'motion', 'design', 'score', 'live']],
             *[REPO/f'b4519b_{t}.py' for t in ['design', 'reader', 'motion', 'score', 'live']],
             *[REPO/f'b4519_{t}.py' for t in ['motion', 'design', 'policy']],
             REPO/'b4518d_eyes.py', REPO/'b4518d_score.py', REPO/'b4518_camera.py']
    for law, j in product(LAWS, range(SHARDS)):
        files.extend(paths(law, j))
    return {f.relative_to(REPO).as_posix():digest(f) for f in files}


def verify(lock):
    if not __debug__ or digest(HERE/'bound.json') != lock:
        raise ValueError('Require the published B45.19c lock')
    assert ledger() == json.loads((HERE/'bound.json').read_bytes())
    _, members, _ = design()
    saved = load(HERE/'design.npz')
    for k, v in members.items():
        same(saved[k], v)
    return members


def make():
    if (HERE/'bound.json').exists():
        raise FileExistsError('Already sealed')
    grid, members, spec = design()
    if not (HERE/'design.npz').exists():
        save(HERE/'design.npz', **members)
    for key, v in members.items():
        same(load(HERE/'design.npz')[key], v)
    nets = prev.networks()
    for j, suffix in product(range(SHARDS), ('', 'T')):
        common = {}
        sub = {k:v[40*j:40*j+40] for k, v in members.items()}
        for head in 'FLR':
            now = perf_counter()
            law = head+suffix
            src, *dest = paths(law, j)
            if not src.exists():
                assert not any(d.exists() for d in dest)
                save(src, **render(sub, law, grid))
            raw = load(src)
            for k, v in sub.items():
                same(v, raw[k])
            for key in ('white', 'entry', 'width', 'polarity', 'hom', 'offset', 'parameters'):
                same(raw[key], common.setdefault(key, raw[key]))
            assert raw['offset'].shape == (40, 2, 4)
            for b, file in enumerate(dest):
                if not file.exists():
                    save(file, **frozen(raw, b, nets, spec))
                with np.load(file, allow_pickle=False) as f:
                    assert f['timings'].shape == (10240, 6)
                    assert f['policies'].shape == (10240, 2, 8, 2)
                    assert f['extra'].shape == (10240, 2, 8)
                    assert f['added'].shape == (10240, 2, 2)
                    assert f['layer'].shape == (10240, 2)
                    assert f['likelihood'].shape == (10240, 3)
                print('TRUST_FREEZE', j, law, ARMS[b], round(perf_counter()-now, 2), flush=True)
    dump(HERE/'bound.json', ledger())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['make', 'verify'])
    ap.add_argument('--lock')
    args = ap.parse_args()
    if args.command == 'make':
        assert not args.lock
        make()
    else:
        verify(args.lock)
    print('TRUST_LOCK', digest(HERE/'bound.json'))
