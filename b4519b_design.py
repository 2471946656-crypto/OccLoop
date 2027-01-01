"""B45.19b. Commit paid predictions and simulated image shards before attaching scores."""
import argparse
from itertools import product
import json
from time import perf_counter
import numpy as np
from b4518_core import ROOT, REPO, digest, load, dump, save, same, check
from b4518d_eyes import SHAPE, READERS
from b4519_design import predict, networks
from b4519_template import template
from b4519b_fit import HERE, PLAN, N, TRAIN
from b4519b_motion import LAWS, render
from b4519b_reader import read
from b4519b_matched import matched

WEIGHTS = 'd9387553c74bc4c929bc38404a89edc1730283482d07a84e8b06dc187dc028d9'
PREVIOUS = '63bf0b18a50d391342108ae967323374d3a292e5e17b61e38849f3b8869c2865'
HEADS = [*READERS, 'E6', 'M6', 'V', 'Vote', 'Plain', 'Flat', 'Drop', 'Rnet']
SHARDS = 3
CASE = np.indices(SHAPE, dtype='i4').reshape(7, -1)
ROWS = np.arange(CASE.shape[1])


def parameters():
    if not __debug__ or digest(HERE/'plan.md') != PLAN or digest(HERE/'trained.json') != WEIGHTS:
        raise ValueError('Require fixed design and fit-only weights with checks enabled')
    spec = json.loads((HERE/'trained.json').read_bytes())
    assert spec['plan'] == PLAN and spec['source'] == TRAIN and spec['examples'] == N
    for name, h in spec['files'].items():
        assert digest(REPO/name) == h
    assert digest(ROOT/'risk/bound.json') == PREVIOUS
    for name, h in json.loads((ROOT/'risk/bound.json').read_bytes()).items():
        if name.endswith(('.py', '.json', 'design.npz')):
            assert digest(REPO/name) == h
    return spec


def design():
    grid = check()
    def order(tag):
        return np.stack([np.random.default_rng([tag, 10, j]).permutation(20) for j in range(6)])
    seed = (1481200000+100*np.arange(6)[:, None]+order(451801)).ravel()
    keep = (order(451802) < 18).ravel()
    flip = np.array([np.random.default_rng([451803, x]).integers(1, 5) for x in seed], 'i1')
    past = [grid[k+'_seed'] for k in ('fit', 'dev', 'test')]
    past.extend(load(ROOT/d/'design.npz')['seed'] for d in
                ('probe', 'repair', 'pause', 'dual', 'exchange', 'risk'))
    assert keep.sum() == 108 and (keep.reshape(6, 20).sum(1) == 18).all()
    assert len(np.unique(np.r_[*past, seed])) == 4000
    for name in json.loads((ROOT/'setup.json').read_bytes())['history']:
        with np.load(REPO/name, allow_pickle=False) as data:
            for k in data.files:
                if 'seed' in k.lower():
                    assert not np.isin(seed, data[k]).any()
    return grid, dict(seed=seed, keep=keep, flip=flip)


def extras(out, spec):
    i, r = CASE[:2]
    speed = out['state'][i, r, 2]
    start = out['prefix'][i, r, 4]
    result = []
    for k in range(2):
        ids = out['lookup'][k]
        finish = out['tail'][ids[:, 3]]
        eyes = out['each'][ids[:, :3]]
        mask = out['mask'][:, k]
        args = speed, start, finish, eyes, bool(k), mask
        e6 = template(*args)[1]
        m6 = matched(*args)[1]
        forced, scores, stages = read(*args, spec)
        decision = np.column_stack([e6, m6, forced]).astype('i1')
        assert np.isin(decision, [0, 1]).all()
        result.append(dict(extra=decision, values=scores, stages=stages))
    return {key:np.stack([a[key] for a in result], 1) for key in result[0]}


def paths(kind, j):
    assert kind in LAWS and 0 <= j < SHARDS
    return tuple(HERE/f'{kind}_{j:02d}_{name}.npz' for name in ('raw', 'out'))


def ledger():
    files = [HERE/'plan.md', HERE/'trained.json', HERE/'design.npz', ROOT/'risk/bound.json',
             ROOT/'risk/selector.json', ROOT/'model.json', ROOT/'dual/trained.json',
             *[REPO/f'b4519b_{x}.py' for x in
               ('reader', 'fit', 'design', 'motion', 'matched', 'score', 'live')],
             *[REPO/f'b4519_{x}.py' for x in ('design', 'motion', 'template', 'score', 'live')],
             REPO/'test_b4519b_role.py']
    for kind, j in product(LAWS, range(SHARDS)):
        files.extend(paths(kind, j))
    return {p.relative_to(REPO).as_posix():digest(p) for p in files}


def verify(lock):
    if not __debug__ or digest(HERE/'bound.json') != lock:
        raise ValueError('Published B45.19b lock required')
    parameters()
    assert ledger() == json.loads((HERE/'bound.json').read_bytes())
    _, members = design()
    saved = load(HERE/'design.npz')
    for k, v in members.items():
        same(v, saved[k])
    return members


def make():
    if (HERE/'bound.json').exists():
        raise FileExistsError('Already sealed')
    spec = parameters()
    grid, members = design()
    if not (HERE/'design.npz').exists():
        save(HERE/'design.npz', **members)
    for k, v in members.items():
        same(load(HERE/'design.npz')[k], v)
    nets = networks()
    for j, suffix in product(range(SHARDS), ('', 'T')):
        common = {}
        sub = {k:v[40*j:40*j+40] for k, v in members.items()}
        for head in 'FLR':
            started = perf_counter()
            law = head+suffix
            src, dest = paths(law, j)
            if not src.exists():
                assert not dest.exists()
                save(src, **render(sub, law, grid))
            raw = load(src)
            for k, v in sub.items():
                same(v, raw[k])
            for key in ('white', 'entry', 'width', 'polarity', 'hom', 'offset', 'parameters'):
                same(raw[key], common.setdefault(key, raw[key]))
            if not dest.exists():
                out = predict(raw, *nets)
                out.update(extras(out, spec))
                save(dest, **out)
            with np.load(dest, allow_pickle=False) as f:
                assert f['choice'].shape == (10240, 12)
                assert f['policies'].shape == (10240, 2, 8, 2)
                assert f['extra'].shape == (10240, 2, 8)
                assert f['values'].shape == (10240, 2, 6)
                assert f['stages'].shape == (10240, 2, 2)
            print('ROLE_FREEZE', j, law, round(perf_counter()-started, 2), flush=True)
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
    print('ROLE_LOCK', digest(HERE/'bound.json'))
