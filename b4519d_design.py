"""B45.19d. Freeze all readings, incl. both paid-bit answers, before release scoring."""
import argparse
from itertools import product
import json
from time import perf_counter
import numpy as np
from b4518_core import ROOT, REPO, digest, save, load, dump, same
from b4519_design import networks
import b4519c_design as previous
from b4519d_fit import HERE, PLAN, TRAIN, expand
from b4519d_features import stereo
from b4519d_motion import LAWS, render
from b4519d_policy import HEADS as NEW, decisions

PRIOR = '0274ed83d5158514de33d57521028d5e07220a83f903bc81968ae650c3d272b0'
WEIGHTS = '6a1d8e7a83c36ab68c2bf42e78a39201a32029ba8ae336ce6da6f33c92cfdc16'
CASE, ROWS = previous.CASE, previous.ROWS
HEADS = [*previous.HEADS, *NEW]
CLOCKS = previous.CLOCKS
SHARDS = 2


def design():
    if (not __debug__ or digest(HERE/'plan.md') != PLAN or
            digest(previous.HERE/'bound.json') != PRIOR or digest(HERE/'weights.json') != WEIGHTS):
        raise ValueError('Fixed plan, historical weights and previous lock required')
    spec = json.loads((HERE/'weights.json').read_bytes())
    assert spec['plan'] == PLAN and spec['train'] == TRAIN and spec['groups'] == 480
    for src, h in {**json.loads((previous.HERE/'bound.json').read_bytes()), **spec['files']}.items():
        if src.endswith(('.md', '.py', '.json', 'design.npz')):
            assert digest(REPO/src) == h, src
    grid, last, role = previous.design()

    def order(tag):
        return np.stack([np.random.default_rng([tag, 12, j]).permutation(20) for j in range(4)])
    seed = (1483200000+100*np.arange(4)[:, None]+order(451801)).ravel()
    keep = (order(451802) < 18).ravel()
    flip = np.array([np.random.default_rng([451803, x]).integers(1, 5) for x in seed], 'i1')
    short = np.zeros(80, bool)
    for j, b in enumerate(np.arange(80).reshape(4, 20)):
        ids = np.random.default_rng([451804, 12, j]).permutation(b[keep[b]])
        short[ids[:9]] = True
        short[b[~keep[b]][0]] = True
    past = [grid[k+'_seed'] for k in ('fit', 'dev', 'test')]
    past.extend(load(ROOT/d/'design.npz')['seed'] for d in
                ('probe', 'repair', 'pause', 'dual', 'exchange', 'risk', 'role', 'trust'))
    same(past[-1], last['seed'])
    assert len(np.unique(np.r_[*past, seed])) == 4200
    assert keep.sum() == 72 and short.sum() == 40 and (short & keep).sum() == 36
    for name in json.loads((ROOT/'setup.json').read_bytes())['history']:
        with np.load(REPO/name, allow_pickle=False) as f:
            for key in f.files:
                if 'seed' in key.lower():
                    assert not np.isin(seed, f[key]).any()
    return grid, dict(seed=seed, keep=keep, flip=flip, short=short), role, spec


def images(raw):
    ids = np.repeat(np.arange(len(raw['seed'])), raw['length'])
    angles = []
    for j in range(0, len(ids), 256):
        ix = np.arange(j, min(j+256, len(ids)))
        angles.append(stereo(expand(raw, ix), raw['hom'][ids[ix]]))
    entry = stereo(raw['entry'].reshape(-1, 2, 120, 160), np.repeat(raw['hom'], 2, 0))
    return dict(planes=np.concatenate(angles), entrance=entry.reshape(40, 2, 2, 8))


def optical(raw, out, k):
    i, rig = CASE[:2]
    ids = out['lookup'][k]
    sensor = out['key'][ids]
    early = raw['entrance'][i, rig]
    end = raw['planes'][sensor[:, 3], [0, 1]]
    origin = end if k else early
    active = [2, 1] if k else [0, 1]
    views = raw['planes'][sensor[:, active], [0, 1]]
    stamp = [9, 8] if k else [5, 6]
    polar = raw['polarity'][i][:, stamp]
    return origin, views, polar


def frozen(raw, block, nets, role, spec):
    out = previous.frozen(raw, block, nets, role)
    i, rig = CASE[:2]
    results = []
    for k in (0, 1):
        ids = out['lookup'][k]
        args = (out['state'][i, rig, 2], out['prefix'][i, rig, 4], out['tail'][ids[:, 3]],
                out['each'][ids[:, :3]], bool(k), out['mask'][:, k], out['extra'][:, k, 2],
                out['layer'][:, k], *optical(raw, out, k), out['address'][:, k], spec)
        results.append(decisions(*args))
    out['joint'], out['ratio'] = (np.stack(field, 1) for field in zip(*results, strict=True))
    return out


def paths(law, j):
    assert law in LAWS and 0 <= j < SHARDS
    return tuple(HERE/f'{law}_{j:02d}_{t}.npz' for t in ['raw', 'same', 'cross'])


def ledger():
    files = [HERE/'plan.md', HERE/'weights.json', HERE/'design.npz', previous.HERE/'bound.json',
             ROOT/'role/trained.json', ROOT/'risk/selector.json', REPO/'test_b4519d_joint.py',
             *[REPO/f'b4519d_{t}.py' for t in
               ['policy', 'motion', 'design', 'fit', 'features', 'score', 'live']],
             *[REPO/f'b4519c_{t}.py' for t in ['design', 'score', 'motion', 'policy', 'live']]]
    for law, j in product(LAWS, range(SHARDS)):
        files.extend(paths(law, j))
    return {f.relative_to(REPO).as_posix():digest(f) for f in files}


def verify(lock):
    if not __debug__ or digest(HERE/'bound.json') != lock:
        raise ValueError('Require the published B45.19d lock')
    assert ledger() == json.loads((HERE/'bound.json').read_bytes())
    _, members, _, _ = design()
    saved = load(HERE/'design.npz')
    for k, v in members.items():
        same(saved[k], v)
    return members


def make():
    if (HERE/'bound.json').exists():
        raise FileExistsError('Already sealed')
    grid, members, role, spec = design()
    if not (HERE/'design.npz').exists():
        save(HERE/'design.npz', **members)
    for key, v in members.items():
        same(load(HERE/'design.npz')[key], v)
    nets = networks()
    for j in range(SHARDS):
        sub = {k:v[40*j:40*j+40] for k, v in members.items()}
        shared = {}
        for law in LAWS:
            tic = perf_counter()
            src, *outputs = paths(law, j)
            if not src.exists():
                assert not any(d.exists() for d in outputs)
                raw = render(sub, law, grid)
                save(src, **raw, **images(raw))
            raw = load(src)
            for k, value in sub.items():
                same(raw[k], value)
            for key in ['white', 'entry', 'hom', 'width', 'polarity', 'parameters']:
                same(raw[key], shared.setdefault((key, law.endswith('T')), raw[key]))
            same(raw['actual'], shared.setdefault(law[0], raw['actual']))
            for b, p in enumerate(outputs):
                if not p.exists():
                    save(p, **frozen(raw, b, nets, role, spec))
                with np.load(p, allow_pickle=False) as f:
                    assert f['timings'].shape == (10240, 6)
                    assert f['joint'].shape == (10240, 2, len(NEW), 2)
                    assert f['ratio'].shape == (10240, 2, len(NEW)-1, 2)
                print('JOINT_FREEZE', j, law, b, round(perf_counter()-tic, 2), flush=True)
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
    print('JOINT_LOCK', digest(HERE/'bound.json'))
