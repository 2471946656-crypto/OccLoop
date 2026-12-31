"""Create the B45.19a unseen paired regimes. No identity scoring here."""
import argparse
from itertools import product
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np

import b4518d_eyes as eyes
from b4518_core import ROOT, REPO, digest, load, save, dump, same
from b4518_probe import params, api
from b4518d_design import run
from b4518x_design import design as prior, ledger as previous, timing_q
from b4519_fit import HERE, PLAN, WEIGHTS
import b4519_motion as motion
import b4519_policy as policy

UPSTREAM = '9850ed8a75a0950fe26ece34a9cf28989e55b64e11dac325434e33fadc36cf76'
MODEL = '7b3cb4d429dd7d497026483770e966cf64dc006feba9706015e83d98e87ba0ee'
CLOCKS = [*eyes.CLOCKS, *policy.ADDED]
SHAPE = eyes.SHAPE
LAWS = motion.LAWS


def design():
    if not __debug__:
        raise RuntimeError('Do not disable verification')
    assert digest(HERE/'plan.md') == PLAN
    assert digest(HERE/'selector.json') == MODEL
    spec = json.loads((HERE/'selector.json').read_bytes())
    assert spec['plan'] == PLAN and spec['rows'] == 245760
    assert spec['reader'] == WEIGHTS == digest(ROOT/'dual/trained.json')
    for p, digest_value in spec['programs'].items():
        assert digest(REPO/p) == digest_value
    assert digest(ROOT/'exchange/bound.json') == UPSTREAM
    assert previous() == json.loads((ROOT/'exchange/bound.json').read_bytes())
    grid, last = prior()

    def order(tag):
        return np.stack([np.random.default_rng([tag, 9, j]).permutation(20) for j in range(10)])
    seed = (1480200000+100*np.arange(10)[:, None]+order(451801)).ravel()
    keep = (order(451802) < 18).ravel()
    flip = np.array([np.random.default_rng([451803, x]).integers(1, 5) for x in seed], 'i1')
    assert keep.sum() == 180 and (keep.reshape(10, 20).sum(1) == 18).all()
    past = [grid[k+'_seed'] for k in ('fit', 'dev', 'test')]
    past.extend(load(ROOT/d/'design.npz')['seed'] for d in
                ('probe', 'repair', 'pause', 'dual', 'exchange'))
    same(last['seed'], past[-1])
    assert len(np.unique(np.r_[*past, seed])) == 3880
    for file in json.loads((ROOT/'setup.json').read_bytes())['history']:
        with np.load(REPO/file, allow_pickle=False) as data:
            for field in data.files:
                if 'seed' in field.lower():
                    assert not np.isin(seed, data[field]).any()
    return grid, dict(seed=seed, keep=keep, flip=flip)


def networks():
    return (params(), api(), json.loads((ROOT/'model.json').read_bytes()),
            json.loads((ROOT/'dual/trained.json').read_bytes()),
            json.loads((HERE/'selector.json').read_bytes()))


def predict(raw, model, engine, original, trained, selector):
    # Run the old comparison in a single process with new camera sources.
    with patch.object(eyes, 'recipes', motion.assign):
        out = run(raw, model, engine, original, trained)
    i, r = np.indices(SHAPE).reshape(7, -1)[:2]
    first = out['lookup'][0, :, 0]
    same(first, out['lookup'][1, :, 0])
    sixth = out['each'][first]
    choice, costs, turn = policy.decide(out['state'][i, r, 2], out['prefix'][i, r, 4],
                                        sixth, selector)
    same(choice[:, 0], timing_q(sixth)[0])
    out.update(choice=np.column_stack([out['choice'], choice]), delta=costs, turn=turn)
    return out


def paths(law, j):
    assert law in LAWS and 0 <= j < 5
    return tuple(HERE/f'{law}_{j:02d}_{k}.npz' for k in ('raw', 'out'))


def ledger():
    _, expected = design()
    target = load(HERE/'design.npz')
    for k, v in expected.items():
        same(v, target[k])
    files = [HERE/'design.npz', HERE/'plan.md', HERE/'selector.json', HERE/'extra.md',
             ROOT/'exchange/bound.json', ROOT/'dual/trained.json', ROOT/'model.json',
             *[REPO/f'b4519_{p}.py' for p in
               ('policy', 'motion', 'fit', 'design', 'score', 'check', 'live', 'template')],
             *[REPO/f'b4518{p}.py' for p in
               ('_optics', 'd_audit', 'd_score', 'd_eyes', 'd_design', 'x_design')],
             REPO/'test_b4519.py', REPO/'test_b4519_eval.py']
    for law, j in product(LAWS, range(5)):
        files.extend(paths(law, j))
    return {p.relative_to(REPO).as_posix():digest(p) for p in files}


def verify(lock):
    if not __debug__ or digest(HERE/'bound.json') != lock:
        raise RuntimeError('Need published B45.19a lock')
    assert ledger() == json.loads((HERE/'bound.json').read_bytes())


def generate():
    if (HERE/'bound.json').exists():
        raise FileExistsError('Already sealed')
    grid, fresh = design()
    if not (HERE/'design.npz').exists():
        save(HERE/'design.npz', **fresh)
    for k, v in fresh.items():
        same(load(HERE/'design.npz')[k], v)
    nets = networks()
    for j, suffix in product(range(5), ('', 'T')):
        sub = {k:v[40*j:40*j+40] for k, v in fresh.items()}
        common = {}
        for head in 'FDC':
            t = perf_counter()
            law = head+suffix
            src, dest = paths(law, j)
            if not src.exists():
                assert not dest.exists()
                save(src, **motion.render(sub, law, grid))
            raw = load(src)
            for k, v in sub.items():
                same(v, raw[k])
            for key in ('white', 'entry', 'width', 'polarity', 'hom', 'offset', 'parameters'):
                same(raw[key], common.setdefault(key, raw[key]))
            if not dest.exists():
                save(dest, **predict(raw, *nets))
            with np.load(dest, allow_pickle=False) as f:
                assert f['choice'].shape == (10240, 12)
                assert f['policies'].shape == (10240, 2, 8, 2)
                assert f['delta'].shape == (10240, 4)
            print('RISK_FREEZE', j, law, round(perf_counter()-t, 2), flush=True)
    dump(HERE/'bound.json', ledger())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['make', 'verify'])
    ap.add_argument('--lock')
    args = ap.parse_args()
    if args.action == 'make':
        assert not args.lock
        generate()
    else:
        verify(args.lock)
    print('RISK_LOCK', digest(HERE/'bound.json'))
