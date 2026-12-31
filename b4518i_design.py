"""Fresh nominal/quartic matched observations. Generate decisions without evaluating identities."""
import argparse
import json
from itertools import product
from time import perf_counter
from unittest.mock import patch

import numpy as np

import b4518_camera as camera
import b4518_probe as prior
import b4518_schedule as schedule
from b4518_core import (ROOT, REPO, SIZE, BRIDGE, LAWS, TIMES, SLOTS, digest, dump, load, save,
                        same, feed, require)
from b45.timing import stable


HERE = ROOT/'repair'
TAGS = ('N', 'Q')
CLOCKS = ('014', '034', 'C', 'Phase', 'Memory', 'Rule', 'U', 'V')
READERS = ('G', 'B', 'P', 'K', 'H', 'T')
PLAN = '59e2bfc8171c382122cfc678d6e7c961a9653b1cf26e57179d183821a32eecd7'
STRESS = 'ba3002d1c9870d592cc0c70800288029cc7d27915f1332547f67e2a74a9fc7f3'
FILES = [HERE/'plan.md', ROOT/'network.json', ROOT/'stream.py', ROOT/'stable.py',
         ROOT/'train.json', ROOT/'probe'/'design.npz', ROOT/'probe'/'bound.json',
         REPO/'b45/reference/online.py',
         *(REPO/f'b4518_{x}.py' for x in ['probe', 'challenge', 'runtime']),
         REPO/'b4514_verify.py', REPO/'b4518i_design.py', REPO/'b4518i_score.py']


def profile(seed):
    gen = np.random.default_rng([451810, int(seed)])
    sign = int(gen.integers(0, 2))*2-1
    return np.array([sign*gen.uniform(.04, .14), gen.uniform(.46, .54)])


def design():
    assert __debug__ and digest(HERE/'plan.md') == PLAN
    assert digest(ROOT/'probe'/'bound.json') == STRESS
    assert require('train') == prior.TRAIN
    assert prior.seal() == json.loads((ROOT/'probe'/'bound.json').read_bytes())
    grid = load(ROOT/'design.npz')
    assert stable.stream.net['source'] == digest(ROOT/'model.json')

    def orders(k):
        return np.stack([np.random.default_rng([k, 4, b]).permutation(20) for b in range(20)])

    seed = (1475800000+100*np.arange(20)[:, None]+orders(451801)).ravel()
    past = [grid[x+'_seed'] for x in ('fit', 'dev', 'test')]
    past.append(load(ROOT/'probe'/'design.npz')['seed'])
    assert len(np.unique(np.r_[*past, seed])) == 2480
    for file, data in json.loads((ROOT/'setup.json').read_bytes())['history'].items():
        assert digest(REPO/file) == data['sha256']
        with np.load(REPO/file, allow_pickle=False) as bank:
            for field in data['sizes']:
                assert not np.isin(seed, bank[field]).any()
    keep = (orders(451802) < 18).ravel()
    flip = np.array([np.random.default_rng([451803, u]).integers(1, 5) for u in seed], 'i1')
    assert keep.sum() == 360
    return grid, dict(seed=seed, keep=keep, flip=flip, profile=np.stack([profile(i) for i in seed]))


def geometry(seed, law, base):
    raw, poses = prior.ORIGINAL(seed, law, base)
    a, c = profile(seed)
    t = TIMES[5:, None]+raw['width'][5:, None]*np.arange(-4, 5)/8

    def bump(sec):
        return a*raw['parameters'][2]*np.maximum(0., 1-((sec-c)/.4)**2)**2

    early, late = bump(t), bump(t-1)
    turn = late if law[0] == 'F' else early
    delta = np.stack([turn, turn, 0.*turn, early+late, turn, turn])
    assert not delta[:, (2, 5)].any()
    moved = prior.rotated(poses, delta)
    same(moved[2], poses[2])
    same(moved[:, (2, 5)], poses[:, (2, 5)])
    raw['actual'][:, 5:] = prior.rotated(raw['actual'][:, 5:], turn[None, :, 4])
    return raw, moved


def filenames(law, j, tag):
    assert law in LAWS and 0 <= j < 10 and tag in TAGS
    return tuple(HERE/f'{law}_{j:02d}_{tag}_{kind}.npz' for kind in ('raw', 'out'))


def supplemental(raw, measures):
    """The only tail information reaching either decision is the first paid pair."""
    state, previous, after = measures
    i, camera_id, mode, event, world = np.indices(prior.SHAPE).reshape(5, -1)
    first = feed(raw['link'], raw['flip'], i, camera_id, mode, event, world, SLOTS[BRIDGE[0]])[:, 0]
    z = state[i, camera_id]
    d = stable.residual(z, previous['center'][i, camera_id, 4], after['center'][first])
    late, fallback, limits = stable.decide(z, d)
    simple = (z[:, 0] >= 0.) & (d <= .05+stable.RADIUS)
    choice = np.column_stack((late, simple)).astype('i1')
    return dict(extra=choice.reshape(*prior.SHAPE, 2), limits=limits.reshape(*prior.SHAPE, 2),
                deviation=d.reshape(prior.SHAPE), fallback=fallback.reshape(prior.SHAPE))


def preflight():
    grid, held = design()
    same(stable.stream.net['C']['weights'],
         json.loads((ROOT/'model.json').read_bytes())['timing']['C']['weights'])
    controls = json.loads((ROOT/'model.json').read_bytes())['timing']['Rule']
    assert controls['residual'] == .05 and controls['memory'] == -.25
    return grid, held


def snapshot():
    _, held = preflight()
    bank = load(HERE/'design.npz')
    for name, col in held.items():
        same(bank[name], col)
    files = [*FILES, HERE/'design.npz']
    for law, j, tag in product(LAWS, range(10), TAGS):
        files.extend(filenames(law, j, tag))
    return {f.relative_to(REPO).as_posix():digest(f) for f in files}


def make():
    if (HERE/'bound.json').exists():
        raise FileExistsError('Already sealed')
    grid, held = preflight()
    if not (HERE/'design.npz').exists():
        save(HERE/'design.npz', **held)
    weights = prior.params()
    engine = prior.api()
    learned = json.loads((ROOT/'model.json').read_bytes())
    for law, j in product(LAWS, range(10)):
        start = perf_counter()
        part = {k:v[SIZE*j:SIZE*(j+1)] for k, v in held.items()}
        header = None
        history = None
        for tag in TAGS:
            a, b = filenames(law, j, tag)
            if not a.exists():
                assert not b.exists()
                source = geometry if tag == 'Q' else prior.ORIGINAL
                with patch.object(camera, 'geometry', source):
                    save(a, **camera.render(part, law, grid))
            raw = load(a)
            for name, value in part.items():
                same(raw[name], value)
            if header is None:
                header = raw
            else:
                for k in ('white', 'entry', 'seed', 'width', 'polarity', 'parameters', 'hom',
                          'ghosts', 'flip', 'jitter', 'envelope', 'radiometry', 'slope', 'beta'):
                    same(raw[k], header[k])
                same(raw['actual'][:, :, [4, 10]], header['actual'][:, :, [4, 10]])
            if not b.exists():
                if history is None:
                    data = schedule.measure_all(raw, weights[-1][0]['meter'], engine)
                    history = data[:2]
                else:
                    tail = schedule.tail_measure(raw['counts'], raw['index'], raw['pixels'],
                                                 raw['length'], raw['hom'])
                    data = (*history, tail)
                policy = supplemental(raw, data)
                original = prior.predict(raw, data, weights, learned)
                assert not (set(policy) & set(original))
                save(b, **original, **policy)
            with np.load(b, allow_pickle=False) as f:
                assert f['policies'].shape == (*prior.SHAPE, 2, 6, 2)
                assert f['choice'].shape == (*prior.SHAPE, 6)
                assert np.isin(f['extra'], (0, 1)).all()
        print('REPAIR_FREEZE', law, j, round(perf_counter()-start, 2), flush=True)
    dump(HERE/'bound.json', snapshot())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['make', 'verify'])
    args = p.parse_args()
    if args.action == 'make':
        make()
    else:
        assert __debug__ and snapshot() == json.loads((HERE/'bound.json').read_bytes())
    print('REPAIR_LOCK', digest(HERE/'bound.json'), flush=True)
