"""Commit both possible answers, timings, images and release masks before validation."""
import argparse
import json
from time import perf_counter
import numpy as np
from b4518_core import REPO, digest, load, save, dump, same
from b4519e_source import (CASE, ROWS, HERE, LAWS, PRIOR, PLAN, SPLITS, design, images, part,
                           prefix, previous, setup)
from b4519e_policy import ADDED, decisions

MODEL = '5754aade7beabc696cf8ee162b462f9b91f6846e4ec6d15c1836ab9b9aec4169'
SHARDS = SPLITS['test'][2]
HEADS = previous.HEADS
CLOCKS = [*previous.CLOCKS, *ADDED]


def model():
    path = HERE/'timing.json'
    if not __debug__ or digest(path) != MODEL:
        raise ValueError('Unexpected fitted timing model')
    info = json.loads(path.read_bytes())
    assert info['plan'] == PLAN and info['prior'] == PRIOR
    for name, expected in info['files'].items():
        assert digest(REPO/name) == expected, name
    return info


def frozen(raw, block, nets, role, spec, rule):
    out = previous.frozen(raw, block, nets, role, spec)
    new, z, x, cell = decisions(*prefix(raw, out), spec['Joint'], rule)
    same(z, out['timings'][:, 3])
    assert not new[~z].any()
    out.update(added_times=new, residual=x, cell=cell)
    return out


def paths(law, j):
    assert law in LAWS and 0 <= j < SHARDS
    return tuple(HERE/f'{law}_{j:02d}_{t}.npz' for t in ['raw', 'same', 'cross'])


def ledger():
    files = [HERE/'plan.md', HERE/'timing.json', HERE/'design.npz', previous.HERE/'bound.json',
             previous.HERE/'weights.json', REPO/'test_b4519e_shift.py']
    files.extend(REPO/('b4519e_'+k+'.py') for k in
                 ['motion', 'source', 'meter', 'bank', 'policy', 'fit', 'live', 'design', 'score'])
    for j in range(SHARDS):
        for law in LAWS:
            files.extend(paths(law, j))
    return {p.relative_to(REPO).as_posix():digest(p) for p in files}


def verify(lock):
    if not __debug__ or digest(HERE/'bound.json') != lock:
        raise ValueError('Require the published validation lock')
    assert ledger() == json.loads((HERE/'bound.json').read_bytes())
    setup()
    model()
    members = design('test')
    saved = load(HERE/'design.npz')
    assert set(saved) == set(members)
    for k, v in members.items():
        same(saved[k], v)
    return members


def make():
    if (HERE/'bound.json').exists():
        raise FileExistsError('Validation bank already sealed')
    grid, role, spec = setup()
    rule = model()
    nets = previous.networks()
    members = design('test')
    if not (HERE/'design.npz').exists():
        save(HERE/'design.npz', **members)
    for k, v in members.items():
        same(load(HERE/'design.npz')[k], v)
    for j in range(SHARDS):
        shared = {}
        for law in LAWS:
            t = perf_counter()
            src, *files = paths(law, j)
            if not src.exists():
                assert not any(p.exists() for p in files)
                save(src, **images('test', j, law, grid))
            raw = load(src)
            for k, v in part('test', j, law).items():
                same(raw[k], v)
            for k in ['white', 'entry', 'hom', 'width', 'polarity', 'parameters', 'offset']:
                same(raw[k], shared.setdefault(k, raw[k]))
            for b, p in enumerate(files):
                if not p.exists():
                    save(p, **frozen(raw, b, nets, role, spec, rule))
                with np.load(p, allow_pickle=False) as f:
                    assert f['timings'].shape == (10240, 6)
                    assert f['joint'].shape == (10240, 2, 9, 2)
                    assert f['added_times'].shape == (10240, 7)
                    assert f['residual'].shape == (10240, 4) and f['cell'].max() < 192
            print('RISK_FREEZE', j, law, round(perf_counter()-t, 2), flush=True)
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
    print('RISK_LOCK', digest(HERE/'bound.json'))
