"""B45.18a. Fresh paired trajectories with and without a shared entry pause.

Generate camera inputs and conditional answers only. The unchanged part of
each paused take is represented by the nominal bytes, never by estimates.
"""
import argparse
from itertools import product
import json
from time import perf_counter
import numpy as np

from b4514_bank import unit
from b4514_grid import TAPS
from b4515k_bank import rotate
from b4515m_camera import expose
from b4515m_field import field
import b4518_camera as camera
import b4518_probe as frozen
from b4518_core import (ROOT, REPO, LAWS, TIMES, digest, dump, load, save, same, check)
from b4518_schedule import measure_all
import b4518i_design as previous

HERE = ROOT/'pause'
BASE = 'c89e1f929ea8dfda40455723fae21cc53d3f874091eb23b32bde1da608685fae'
PLAN = '7812679113e15e6053a4dbd5e63352b52a1ce62dc787518c40ad7c22b71045b7'
SOURCES = ['b4518p_design.py', 'b4518i_design.py', 'b4518i_score.py',
           'b4518i_check.py', 'b4518_countercheck.py', 'b4518_optics.py',
           'b4518_audit.py', 'b4518_margin.py']


def displacement(t, u):
    """Local replacement only, measured relative to the inlet angle."""
    a = np.abs(t)
    if np.any(a > .2):
        raise ValueError('Outside the entry patch')
    x = np.maximum(a-.012, 0.)
    rise = 50*np.minimum(x, .010)**2+np.maximum(x-.010, 0.)
    z = np.clip((a-.040)/.16, 0., 1.)
    return u*np.sign(t)*(rise+.017*z*z*(3-2*z))


def paused_entry(raw, degraded):
    """Integrate the modified trajectory at nine taps with the original sensor."""
    result = np.empty_like(raw['entry'])
    for i, seed in enumerate(raw['seed']):
        r, phi, sign, _, u, _, mx, my, dx, dy = raw['parameters'][i]
        t = raw['width'][i, 4]*TAPS/8
        change = displacement(t, u)
        assert np.max(abs(t)) <= .011 and not change.any()
        shift = np.array([mx, my])+t[:, None]*np.array([dx, dy])
        axis = r*unit(phi+sign*change)
        places = shift[:, None]+np.stack([axis, -axis], axis=1)
        np.testing.assert_allclose(raw['actual'][i, :, 4], np.stack([places[4]]*2),
                                   rtol=0., atol=1.e-14)
        xyz = places+raw['jitter'][i, 4]
        for rig, hom in enumerate([raw['hom'][i], rotate(raw['hom'][i], raw['beta'][i])]):
            result[i, rig] = expose(int(seed), hom, raw['polarity'][i, 4], xyz[None],
                                    raw['radiometry'][i], degraded, field('T', raw['slope'][i]))[0, 0]
    return result


def scheduled_files(law, j):
    assert law in LAWS and 0 <= j < 10
    return [HERE/f'{law}_{j:02d}_{k}.npz' for k in
            (('raw', 'N') if law.startswith('F') else ('raw', 'N', 'W'))]


def source():
    assert __debug__ and digest(HERE/'plan.md') == PLAN
    assert digest(ROOT/'repair/bound.json') == BASE
    for path, h in json.loads((ROOT/'repair/bound.json').read_bytes()).items():
        assert digest(REPO/path) == h
    grid, _ = previous.preflight()

    def order(k):
        return np.stack([np.random.default_rng([k, 5, b]).permutation(20) for b in range(20)])
    seed = (1476800000+100*np.arange(20)[:, None]+order(451801)).ravel()
    keep = (order(451802) < 18).ravel()
    flip = np.array([np.random.default_rng([451803, x]).integers(1, 5) for x in seed], 'i1')
    seen = [grid[k+'_seed'] for k in ['fit', 'dev', 'test']]
    seen.extend(load(ROOT/d/'design.npz')['seed'] for d in ['probe', 'repair'])
    assert len(np.unique(np.concatenate(seen+[seed]))) == 2880
    for name in json.loads((ROOT/'setup.json').read_bytes())['history']:
        with np.load(REPO/name, allow_pickle=False) as f:
            for key in f.files:
                if 'seed' in key.lower():
                    assert not np.isin(seed, f[key]).any()
    assert keep.sum() == 360 and (keep.reshape(20, -1).sum(1) == 18).all()
    # Only the inlet exposure intersects the local patch.
    assert max(TIMES[:4])+.011 < -.2 and min(TIMES[5:])-.011 > .2
    return grid, dict(seed=seed, keep=keep, flip=flip)


def seal():
    _, fresh = source()
    for name, v in load(HERE/'design.npz').items():
        same(v, fresh[name])
    paths = [HERE/'design.npz', HERE/'plan.md', ROOT/'repair/bound.json',
             *(REPO/f for f in SOURCES)]
    for law, j in product(LAWS, range(10)):
        paths.extend(scheduled_files(law, j))
    return {p.relative_to(REPO).as_posix():digest(p) for p in paths}


def take(raw, weights, api, learned):
    signals = measure_all(raw, weights[-1][0]['meter'], api)
    controls = previous.supplemental(raw, signals)
    answers = frozen.predict(raw, signals, weights, learned)
    assert not set(controls).intersection(answers)
    return {**answers, **controls}


def scene(law, j, panel):
    assert panel in ('N', 'W')
    paths = scheduled_files(law, j)
    archive = load(paths[0])
    change = 'stop' in archive
    assert change == law.startswith('D')
    if change:
        entry = archive.pop('stop')
        if panel == 'W':
            archive['entry'] = entry
    return archive, load(paths[2 if change and panel == 'W' else 1])


def generate():
    if (HERE/'bound.json').exists():
        raise FileExistsError('Already frozen')
    grid, design = source()
    if not (HERE/'design.npz').exists():
        save(HERE/'design.npz', **design)
    for k, v in design.items():
        same(v, load(HERE/'design.npz')[k])
    weights, api = frozen.params(), frozen.api()
    learned = json.loads((ROOT/'model.json').read_bytes())
    for j, suffix in product(range(10), ['', 'T']):
        start = perf_counter()
        first = None
        for kind in 'FD':
            law = kind+suffix
            paths = scheduled_files(law, j)
            part = {k:v[40*j:40*j+40] for k, v in design.items()}
            if not paths[0].exists():
                assert not any(p.exists() for p in paths[1:])
                raw = camera.render(part, law, grid)
                if kind == 'D':
                    raw['stop'] = paused_entry(raw, bool(suffix))
                save(paths[0], **raw)
            data = load(paths[0])
            for k, v in part.items():
                same(data[k], v)
            if kind == 'F':
                first = data
            else:
                for k in ('seed', 'white', 'width', 'polarity', 'parameters', 'flip',
                          'hom', 'beta', 'slope', 'jitter', 'radiometry', 'ghosts', 'envelope'):
                    same(first[k], data[k])
                stop = data.pop('stop')
                same(first['entry'], stop)
            for panel, file in zip('NW', paths[1:]):
                if not file.exists():
                    packet = data if panel == 'N' else dict(data, entry=stop)
                    save(file, **take(packet, weights, api, learned))
                with np.load(file, allow_pickle=False) as f:
                    assert f['policies'].shape == (*frozen.SHAPE, 2, 6, 2)
                    assert f['extra'].shape == (*frozen.SHAPE, 2)
        print('PAUSE_FREEZE', j, suffix or 'normal', round(perf_counter()-start, 2), flush=True)
    dump(HERE/'bound.json', seal())


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('action', choices=['make', 'verify'])
    if args.parse_args().action == 'make':
        generate()
    else:
        assert __debug__ and seal() == json.loads((HERE/'bound.json').read_bytes())
    print('PAUSE_LOCK', digest(HERE/'bound.json'), flush=True)
