"""Freeze aligned camera data and conditional answers before scoring B45.18b."""
import argparse
import json
from itertools import product
from time import perf_counter
import numpy as np
from b4518_core import ROOT, REPO, LAWS, TIMES, digest, dump, save, load, same
from b4518_camera import render
from b4518_probe import params, api
from b4518_read import packet
from b4518p_design import source as previous, paused_entry
from b4518d_eyes import HERE, SHAPE, MENU, prepare, choose, READERS
from b4518d_model import compare
from b4518d_fit import PLAN, N

BASE = 'bdbf5c09602b908a8cc378b746f15e082cc2764eb8ed90f8f9e7491067d72988'
PROGRAMS = ['eyes', 'model', 'fit', 'design', 'stats']


def source():
    assert __debug__ and digest(HERE/'plan.md') == PLAN
    assert digest(ROOT/'pause/bound.json') == BASE
    for path, h in json.loads((ROOT/'pause/bound.json').read_bytes()).items():
        assert digest(REPO/path) == h
    grid, prev = previous()

    def order(tag):
        return np.stack([np.random.default_rng([tag, 6, b]).permutation(20) for b in range(20)])
    seed = (1477800000+100*np.arange(20)[:, None]+order(451801)).ravel()
    keep = (order(451802) < 18).ravel()
    flip = np.array([np.random.default_rng([451803, u]).integers(1, 5) for u in seed], 'i1')
    seen = [grid[k+'_seed'] for k in ('fit', 'dev', 'test')]
    seen.extend(load(ROOT/d/'design.npz')['seed'] for d in ['probe', 'repair', 'pause'])
    same(prev['seed'], seen[-1])
    assert len(np.unique(np.concatenate(seen+[seed]))) == 3280
    for file in json.loads((ROOT/'setup.json').read_bytes())['history']:
        with np.load(REPO/file, allow_pickle=False) as f:
            for field in f.files:
                if 'seed' in field.lower():
                    assert not np.isin(seed, f[field]).any()
    assert keep.sum() == 360 and (keep.reshape(20, 20).sum(1) == 18).all()
    return grid, dict(seed=seed, keep=keep, flip=flip)


def paths(law, j):
    assert law in LAWS and 0 <= j < 10
    return tuple(HERE/f'{law}_{j:02d}_{tag}.npz' for tag in ('raw', 'out'))


def stopped(raw):
    return dict(raw, entry=raw['stop']) if 'stop' in raw else raw


def run(raw, model, engine, prior, trained):
    case, lookup, key, state, prefix, tail, each = prepare(raw, model[-1][0]['meter'], engine)
    i, r = case[:2]
    choice = choose(state[i, r], prefix['center'][i, r, 4],
                    tail['center'][lookup[0, :, 0]], prior['timing'])
    all_rows = []
    for ids, slots in zip(lookup, MENU, strict=True):
        # A cache key is an exact pointer to the five historical pairs and
        # four received pairs. Never include a fault, law or truth identifier.
        _, take, restore = np.unique(np.column_stack([i, r, ids]), axis=0,
                                     return_index=True, return_inverse=True)
        batches = []
        for offset in range(0, len(take), 384):
            rows = take[offset:offset+384]
            sample = i[rows], r[rows]
            measured = packet(raw, prefix, tail, slots, sample, ids[rows])
            batches.append(compare(state[sample], measured, each[ids[rows, :3]],
                                   TIMES[slots], model, prior['reader'], trained))
        all_rows.append({k:np.concatenate([d[k] for d in batches])[restore.ravel()]
                         for k in batches[0]})
    cached = {k:np.stack([d[k] for d in all_rows], 1) for k in all_rows[0]}
    return dict(state=state, prefix=prefix['center'], key=key, lookup=lookup,
                tail=tail['center'], each=each, choice=choice, **cached)


def ledger():
    _, fresh = source()
    for k, v in fresh.items():
        same(load(HERE/'design.npz')[k], v)
    files = [HERE/'design.npz', HERE/'trained.json', HERE/'plan.md',
             ROOT/'pause/bound.json', ROOT/'model.json', ROOT/'train.json',
             *(REPO/f'b4518d_{n}.py' for n in PROGRAMS)]
    for law, j in product(LAWS, range(10)):
        files.extend(paths(law, j))
    return {p.relative_to(REPO).as_posix():digest(p) for p in files}


def generate(lock):
    if (HERE/'bound.json').exists():
        raise FileExistsError('Already sealed')
    assert digest(HERE/'trained.json') == lock
    trained = json.loads((HERE/'trained.json').read_bytes())
    assert trained['plan'] == PLAN and trained['K']['examples'] == trained['J']['examples'] == N
    grid, fresh = source()
    if not (HERE/'design.npz').exists():
        save(HERE/'design.npz', **fresh)
    for k, v in fresh.items():
        same(load(HERE/'design.npz')[k], v)
    model, engine = params(), api()
    prior = json.loads((ROOT/'model.json').read_bytes())
    for j, suffix in product(range(10), ['', 'T']):
        part = {k:v[40*j:40*j+40] for k, v in fresh.items()}
        for kind in 'FD':
            then = perf_counter()
            law = kind+suffix
            src, dest = paths(law, j)
            if not src.exists():
                assert not dest.exists()
                raw = render(part, law, grid)
                if kind == 'D':
                    raw['stop'] = paused_entry(raw, bool(suffix))
                save(src, **raw)
            data = load(src)
            for k, v in part.items():
                same(data[k], v)
            if kind == 'F':
                first = data
            else:
                for k in ('seed', 'white', 'width', 'polarity', 'parameters', 'flip',
                          'hom', 'beta', 'slope', 'jitter', 'radiometry', 'ghosts', 'envelope'):
                    same(first[k], data[k])
                same(first['entry'], data['stop'])
            if not dest.exists():
                save(dest, **run(stopped(data), model, engine, prior, trained))
            with np.load(dest, allow_pickle=False) as f:
                assert f['policies'].shape == (np.prod(SHAPE), 2, len(READERS), 2)
                assert f['lookup'].shape == (2, np.prod(SHAPE), 4)
            print('DUAL_FREEZE', j, law, round(perf_counter()-then, 2), flush=True)
    dump(HERE/'bound.json', ledger())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['make', 'verify'])
    ap.add_argument('--weights', required=True)
    args = ap.parse_args()
    assert __debug__ and digest(HERE/'trained.json') == args.weights
    if args.action == 'make':
        generate(args.weights)
    else:
        assert ledger() == json.loads((HERE/'bound.json').read_bytes())
    print('DUAL_LOCK', digest(HERE/'bound.json'), flush=True)
