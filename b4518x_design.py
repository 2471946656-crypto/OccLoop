"""B45.18b-X. New seed blocks, frozen models, opposite-world substitution."""
import argparse
from itertools import product
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np

import b4518d_eyes as optics
from b4518_camera import render
from b4518_core import ROOT, REPO, LAWS, TRIGGERS, digest, load, save, dump, same
from b4518_probe import params, api
from b4518p_design import paused_entry
from b4518d_design import source as prior, ledger as previous, run
from b4518d_eyes import contrast

HERE = ROOT/'exchange'
PLAN = 'cc2e521a5d0949f7cf936c2a664dec900e1d606cf997565fb716059bbac53865'
UPSTREAM = '9b1bced7ff7c64a5a3cde0f202070b7c5c02494be84da3416f7168b252ee4173'
SHAPE = (40, 2, 2, 1, 4, 4, 2)  # X is the sole substitution mechanism
CLOCKS = ['014', '034', 'U', 'Phase', 'C', 'V', 'Q']


def design():
    assert __debug__ and digest(HERE/'plan.md') == PLAN
    assert digest(ROOT/'dual/bound.json') == UPSTREAM
    assert previous() == json.loads((ROOT/'dual/bound.json').read_bytes())
    grid, last = prior()

    def order(tag):
        return np.stack([np.random.default_rng([tag, 7, j]).permutation(20) for j in range(20)])
    seed = (1478800000+100*np.arange(20)[:, None]+order(451801)).ravel()
    keep = (order(451802) < 18).ravel()
    flip = np.array([np.random.default_rng([451803, x]).integers(1, 5) for x in seed], 'i1')
    assert keep.sum() == 360 and (keep.reshape(20, 20).sum(1) == 18).all()
    past = [grid[k+'_seed'] for k in ('fit', 'dev', 'test')]
    past.extend(load(ROOT/d/'design.npz')['seed'] for d in ('probe', 'repair', 'pause', 'dual'))
    same(last['seed'], past[-1])
    assert len(np.unique(np.r_[*past, seed])) == 3680
    for file in json.loads((ROOT/'setup.json').read_bytes())['history']:
        with np.load(REPO/file, allow_pickle=False) as data:
            for field in data.files:
                if 'seed' in field.lower():
                    assert not np.isin(seed, data[field]).any()
    return grid, dict(seed=seed, keep=keep, flip=flip)


def flip_one(raw, slots, case):
    i, rig, mode, arm, left, right, w = case
    assert not arm.any()
    tick = slots[5:]-5
    bad = tick[None, :, None] == TRIGGERS[np.column_stack([left, right])][:, None, :]
    order = ((mode[:, None] == 1) & (raw['flip'][i, None] == np.arange(1, 5))).astype(int)
    # A fault means seeing the *other* identity history at that window.
    source = w[:, None, None] ^ bad
    return raw['link'][i[:, None, None], rig[:, None, None], order[:, :, None],
                       source, tick[None, :, None]]


def timing_q(sixth):
    """Choose 014 if the acute difference of the two observed axes exceeds 45 degrees."""
    if sixth.ndim != 4 or sixth.shape[1:] != (2, 2, 2) or not np.isfinite(sixth).all():
        raise ValueError('Need two measured unoriented axes')
    score = contrast(sixth[:, None])[:, 0]
    if not np.isfinite(score).all():
        raise ValueError('Degenerate axes')
    return (score <= .5).astype('i1'), score


def predict(raw, model, engine, prior_net, learned):
    # Reuse the sealed readout implementation verbatim. Only the simulator's
    # source selection and single-arm loop bound change inside this serial call.
    with patch.object(optics, 'SHAPE', SHAPE), patch.object(optics, 'recipes', flip_one):
        result = run(raw, model, engine, prior_net, learned)
    first = result['lookup'][0, :, 0]
    same(first, result['lookup'][1, :, 0])
    late, discrepancy = timing_q(result['each'][first])
    result['choice'] = np.column_stack([result['choice'], late])
    result['discrepancy'] = discrepancy
    return result


def paths(law, j):
    assert law in LAWS and 0 <= j < 10
    return tuple(HERE/f'{law}_{j:02d}_{k}.npz' for k in ['raw', 'out'])


def ledger():
    _, target = design()
    for k, v in target.items():
        same(v, load(HERE/'design.npz')[k])
    files = [HERE/'design.npz', HERE/'plan.md', HERE/'warning.md', ROOT/'dual/bound.json', ROOT/'dual/trained.json',
             *[REPO/f'b4518x_{j}.py' for j in ['design', 'score', 'audit', 'live', 'witness', 'warning']],
             REPO/'b4518d_score.py', REPO/'b4518d_audit.py']
    for law, j in product(LAWS, range(10)):
        files.extend(paths(law, j))
    return {f.relative_to(REPO).as_posix():digest(f) for f in files}


def generate():
    if (HERE/'bound.json').exists():
        raise FileExistsError('Already sealed')
    grid, fresh = design()
    if not (HERE/'design.npz').exists():
        save(HERE/'design.npz', **fresh)
    for k, v in fresh.items():
        same(load(HERE/'design.npz')[k], v)
    model, engine = params(), api()
    original = json.loads((ROOT/'model.json').read_bytes())
    trained = json.loads((ROOT/'dual/trained.json').read_bytes())
    for j, tail in product(range(10), ['', 'T']):
        sub = {k:v[j*40:j*40+40] for k, v in fresh.items()}
        for head in 'FD':
            t = perf_counter()
            law = head+tail
            src, dest = paths(law, j)
            if not src.exists():
                assert not dest.exists()
                raw = render(sub, law, grid)
                if head == 'D':
                    raw['stop'] = paused_entry(raw, bool(tail))
                save(src, **raw)
            raw = load(src)
            for k, v in sub.items():
                same(raw[k], v)
            if head == 'F':
                entry = raw['entry']
            else:
                raw['entry'] = raw.pop('stop')
                same(entry, raw['entry'])
            if not dest.exists():
                save(dest, **predict(raw, model, engine, original, trained))
            with np.load(dest, allow_pickle=False) as f:
                assert f['choice'].shape == (5120, 7)
                assert f['policies'].shape == (5120, 2, 8, 2)
            print('EXCHANGE_FREEZE', j, law, round(perf_counter()-t, 2), flush=True)
    dump(HERE/'bound.json', ledger())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['make', 'verify'])
    if p.parse_args().action == 'make':
        generate()
    else:
        assert ledger() == json.loads((HERE/'bound.json').read_bytes())
    print('EXCHANGE_LOCK', digest(HERE/'bound.json'), flush=True)
