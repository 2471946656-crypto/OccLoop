"""Descriptive, never alters Q timing, answers, physical masks or the roster."""
import argparse
from itertools import product
import json
import numpy as np
from b4518_core import REPO, LAWS, digest, dump, load, same, save
from b4518d_score import symbols
from b4518x_design import SHAPE, HERE, ledger, paths
from b4518x_score import table
from b4518x_live import Geometric


def warning(positions):
    """One boolean per sequence given only its three acquired stereo estimates.

    Input axes are sequence, time, camera, measured centre, xy. The centres
    need not be in the same order across either cameras or time steps.
    """
    measures = np.asarray(positions, dtype=np.float64)
    if measures.ndim != 5 or measures.shape[1:] != (3, 2, 2, 2):
        raise ValueError('Need three stereo observations')
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        v = measures[..., 1, :]-measures[..., 0, :]
        norm = (v*v).sum(-1)
        if not np.isfinite(norm).all() or (norm <= 0).any():
            raise ValueError('Invalid axes')
        a, b = v[:, :, 0], v[:, :, 1]
        disagreement = 2*((a*b).sum(-1))**2 < norm[:, :, 0]*norm[:, :, 1]
        return disagreement.sum(1) >= 2


def after_observations(receiver):
    if receiver._count not in (8, 9):
        raise ValueError('Requires the three acquired internal stereo pairs')
    return bool(warning(receiver._eye.transpose(1, 0, 2, 3)[None])[0])


def tally(raw, out):
    i, rig, mode, _, left, right, w = np.indices(SHAPE).reshape(7, -1)
    panel = (left != right).astype(int)
    step = out['choice'][:, 6]
    take = np.arange(len(step)), step
    slots = out['lookup'][step, np.arange(len(step))]
    positions = out['each'][slots[:, :3]]
    flag = warning(positions)
    # Cross-check the detector with principal angles and no dot products.
    v = positions[..., 1, :]-positions[..., 0, :]
    angles = np.arctan2(v[..., 1], v[..., 0])
    spread = np.abs(np.sin(angles[:, :, 0]-angles[:, :, 1]))
    same(flag, np.sum(spread > np.sqrt(.5), 1) >= 2)
    same(step, spread[:, 0] <= np.sqrt(.5))
    low = abs(out['margins'][take][:, 2]) < np.log(19.)
    # The following can only be evaluated offline and never enter the flag.
    exact = symbols(raw)[out['key'][slots], np.arange(2)].reshape(len(i), -1)
    context = np.column_stack([i, rig, mode, panel, step, exact])
    _, ref, inv = np.unique(context, axis=0, return_index=True, return_inverse=True)
    code = inv.ravel()
    xy = np.stack([out['prefix'][i, rig, 4], out['tail'][slots[:, -1]]], 1)
    truth_xy = raw['actual'][i, w][:, [4, 10]]
    alignment = ((xy[:, :, 1]-xy[:, :, 0])*(truth_xy[:, :, 1]-truth_xy[:, :, 0])).sum(2)
    assert (alignment != 0).all()
    truth = (alignment[:, 0] < 0) != (alignment[:, 1] < 0)
    labels = np.bincount(code*2+truth, minlength=2*len(ref)).reshape(-1, 2)
    mixed = labels[code].min(1) > 0
    balanced = labels[code, 0] == labels[code, 1]
    policies = out['policies'][take][:, 4]
    same(policies[:, 0], policies[:, 1])
    for item in (low, flag, policies, mixed, balanced):
        same(item, item[ref][code])
    miss = policies[:, 0] != truth
    raw_miss = out['raw'][take][:, 4, 0] != truth
    def count(values):
        result = np.zeros((40, 2, 2), 'i4')
        np.add.at(result, (i, panel), values)
        return result
    both = np.column_stack([flag, low])
    outdata = {'alerts':count(both)}
    for name, bit in [('n', np.ones(len(i), bool)), ('mixed', mixed), ('balanced', balanced),
                      ('errors', miss), ('mixed_errors', miss & mixed), ('balanced_errors', miss & balanced),
                      ('raw_high', ~low), ('raw_high_errors', raw_miss & ~low)]:
        outdata[name] = count(np.column_stack([bit, bit]))
        outdata[name+'_alert'] = count(both & bit[:, None])
    return outdata


def main(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    assert ledger() == json.loads((HERE/'bound.json').read_bytes())
    core = load(HERE/'groups.npz')
    pieces, rows, live = [], [], {}
    for j in range(10):
        lawdata = []
        for law in LAWS:
            raw, out = (load(p) for p in paths(law, j))
            sums = tally(raw, out)
            lawdata.append(sums)
        pieces.append({k:np.stack([x[k] for x in lawdata], 1) for k in lawdata[0]})
    data = {k:np.concatenate([x[k] for x in pieces]) for k in pieces[0]}
    for u in range(2):
        for key, what in [('n', 'n'), ('mixed', 'ambiguous'), ('raw_high', 'high'),
                          ('raw_high_errors', 'high_wrong')]:
            target = core[what][:, :, 6]
            if key.startswith('raw_'):
                target = target[..., 2]
            same(data[key][..., u].sum(1), target)
        same(data['errors'][..., u].sum(1)*20, core['loss'][:, :, 6, 4])
    for suffix in ('', '_alert'):
        same(data['balanced'+suffix], 2*data['balanced_errors'+suffix])
    same(data['alerts'], data['n_alert'])
    same(data['alerts'][...,1]+data['raw_high'][...,1], data['n'][...,1])
    assert not data['raw_high_errors_alert'][...,1].any()
    assert not data['raw_high_alert'][...,1].any()
    same(data['mixed_alert'][...,1].sum(1)+core['high_ambiguous'][:, :, 6, 2],
         core['ambiguous'][:, :, 6])
    assert (data['mixed'] >= data['balanced']).all()
    for j, panel in enumerate('SA'):
        for k, alert in enumerate(['twice', 'low_J']):
            for law in ['all', *LAWS]:
                ix = slice(None) if law == 'all' else LAWS.index(law)
                entry = {name:int(x[core['keep'], ix, j, k].sum()) for name, x in data.items()}
                entry.update(missed=entry['mixed']-entry['mixed_alert'],
                             false_alert=entry['alerts']-entry['mixed_alert'],
                             errors_no_alert=entry['errors']-entry['errors_alert'])
                rows.append(dict(panel=panel, flag=alert, law=law, **entry))
        with np.load(HERE/f'example_{panel}.npz', allow_pickle=False) as packet:
            agent = Geometric(packet['hom'])
            for step in zip(packet['gray'], packet['width'], packet['polarity'], packet['times'], strict=True):
                agent.push(*step)
                if agent._count == 8:
                    early = after_observations(agent)
            live[panel] = after_observations(agent)
            assert live[panel] == early
    f = HERE/'warnings.npz'
    want = dict(seed=core['seed'], keep=core['keep'], **data)
    if not f.exists():
        save(f, **want)
    check = load(f)
    assert set(check) == set(want)
    for k in check:
        same(check[k], want[k])
    table('warnings.csv', rows)
    dump(HERE/'warnings.json', dict(lock=lock, motion_order=list(LAWS), flags=['twice', 'low_J'],
             program=digest(REPO/'b4518x_warning.py'), example_flags=live,
             groups=digest(f), table=digest(HERE/'warnings.csv')))
    print('X_WARNING_REPLAY', live)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', required=True)
    main(parser.parse_args().lock)
