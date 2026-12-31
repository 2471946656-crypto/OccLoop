"""Descriptive checks fixed before B45.19a capture. E6 and support of the fitted clock."""
import argparse
from itertools import product
import json
import numpy as np

from b4518_core import load, save, dump, same
from b4518_schedule import angle, wrap
from b4518d_score import group_sum
from b4519_design import HERE, LAWS, CLOCKS, paths, verify
from b4519_score import CASE, table, PANEL
from b4519_policy import features


def template(speed, start, finish, eyes, late, mask):
    """The three known motion families, each in both directions. No law or event input."""
    initial = angle(start)
    sign = np.where(speed < 0, -1., 1.)
    exit_angle = sign*(angle(finish)-initial)
    magnitude = (wrap(exit_angle)+np.pi/2)/.983
    f, d = magnitude.clip(.65, 1.05), magnitude.clip(.8, 1.1)
    measured = (angle(eyes)-initial[:, None, None])*sign[:, None, None]
    rate = np.pi/1.864
    n = len(speed)
    predictions = []
    for direction in (1., -1.):
        z = direction*rate
        at7 = .233*f+direction*np.pi/2 if late else np.full(n, .699*z)
        predictions.append(np.column_stack([np.full(n, .358*z), at7, .608*f+direction*np.pi/2]))
    for before in (1.25, rate):
        end = .983*d
        after = (end-.388*before)/.578
        for direction in (1., -1.):
            z = direction*rate
            at7 = end+.233*z if late else end-.233*after
            predictions.append(np.column_stack([np.full(n, .358*before), at7, end+.574*z]))
    errors = wrap(measured[:, None]-np.stack(predictions, 1)[..., None])
    cost = np.log1p((errors/.02)**2).sum((2, 3))
    pick = np.argmax(cost <= cost.min(1)[:, None]+1.e-12, axis=1)
    vote = (pick % 2 == 0) ^ (np.cos(exit_angle) < 0)
    return cost, np.where(mask == 3, vote, mask == 2)


def cross_check(speed, start, finish, eyes, late, mask):
    """Independent computation from the shutter-center times and continuous trajectory."""
    def axis(pair):
        v = pair[..., 1, :]-pair[..., 0, :]
        return v[..., 0]+1j*v[..., 1]
    orientation = np.sign(speed)
    base = axis(start)
    exit_ratio = axis(finish)/base
    angle_end = np.angle(exit_ratio**2)*orientation*.5
    n = len(base)
    f = np.clip((angle_end+np.pi/2)/.983, .65, 1.05)[:, None]
    d = np.clip((angle_end+np.pi/2)/.983, .80, 1.10)[:, None]
    t = np.array([.375, 1.25 if late else .75, 1.625])[None]
    def primitive(y):
        return np.maximum(y-.01, 0)+np.clip(y, 0., .01)**2*50
    def split(x, y):
        return primitive(t-x-.012)-primitive(t-y+.022)
    actual = (axis(eyes)/base[:, None, None])**2
    h = np.pi/1.864
    costs = []
    for first in (None, 1.25, h):
        if first is None:
            travel = f*primitive(t-1.012)
            turn = h*(split(0., .625)+split(.625, 1.))
        else:
            last = (.983*d-.388*first)/.578
            travel = first*primitive(t-.012)+(last-first)*primitive(t-.4)-last*primitive(t-.978)
            turn = h*(split(1., 1.375)+split(1.375, 2.))
        for delta in (turn, -turn):
            z = np.exp(-2j*orientation[:, None]*(travel+delta))
            mismatch = .5*np.angle(actual*z[:, :, None])
            costs.append(np.sum(np.log(1.+2500*mismatch**2), (1, 2)))
    costs = np.stack(costs, 1)
    win = np.full(n, -1)
    for k in range(5, -1, -1):
        win[costs[:, k] <= costs.min(1)+1.e-12] = k
    pick = np.logical_xor(exit_ratio.real < 0, win % 2 == 0)
    pick[mask != 3] = mask[mask != 3] == 2
    return costs, pick


def raw_parameters(selector):
    result = {}
    for kind, name, use in [('I', 'I', [0, 1]), ('Ord', 'I', [0]), ('Full', 'Full', [0, 1])]:
        spec = selector[name]
        slope = np.asarray(spec['weight'])[:, use].sum(1)/spec['scale']
        const = float(np.asarray(spec['intercept'])[use].sum()-slope@spec['mean'])
        result[kind] = dict(offset=const, coefficients=slope.tolist())
    return result


def score_block(raw, out, linear, checks, law, j):
    i, r, m, a, l, h, w = CASE
    idx = np.arange(len(i))
    start = out['prefix'][i, r, 4]
    finish = out['tail'][out['lookup'][0, :, -1]]
    measured = np.stack([start, finish], 1)
    real = raw['actual'][i, w][:, [4, 10]]
    distance = ((measured-real)**2).sum((2, 3))-((measured-real[:, :, ::-1])**2).sum((2, 3))
    assert (distance != 0.).all()
    truth = (distance[:, 0] < 0.) ^ (distance[:, 1] < 0.)
    scores, erased, error = [], [], []
    for late in [False, True]:
        k = int(late)
        eyes = out['each'][out['lookup'][k, :, :3]]
        mask = out['mask'][:, k]
        args = out['state'][i, r, 2], start, finish, eyes, late, mask
        cost, chosen = template(*args)
        reference, pred = cross_check(*args)
        same(chosen, pred)
        spread = abs(cost-reference).max()
        assert spread < 1.e-9
        scores.append(float(spread))
        erased.append((mask & (1 << chosen.astype(int))) == 0)
        error.append(chosen != truth)
    loss = np.stack(error, 1)
    outside = np.stack(erased, 1)
    assert not outside.any()
    counts = np.stack([group_sum(loss[idx, c], CASE) for c in out['choice'].T], -1)
    x = features(out['turn'])
    forward = (out['turn'] >= 0.).all(1)
    same(forward, out['choice'][:, CLOCKS.index('Z')])
    for kind, par in linear.items():
        v = par['coefficients']
        y = par['offset']+x[:, :len(v)]@v
        target = {'Ord':out['delta'][:, 0], 'I':out['delta'][:, :2].sum(1),
                  'Full':out['delta'][:, 2:].sum(1)}[kind]
        np.testing.assert_allclose(y, target, rtol=0., atol=1.e-12)
        same(y >= 0., out['choice'][:, CLOCKS.index(kind)])
        for arm, seen in product(range(2), (True, False)):
            pick = (a == arm) & (forward == seen) & raw['keep'][i]
            if pick.any():
                checks.append(dict(shard=j, law=law, arm='XY'[arm], clock=kind,
                                   both_forward=int(seen), n=int(pick.sum()),
                                   minimum=float(y[pick].min()), maximum=float(y[pick].max()),
                                   different_Z=int(((y[pick] >= 0.) != seen).sum())))
    return counts, max(scores)


def main(lock):
    verify(lock)
    data = load(HERE/'groups.npz')
    linear = raw_parameters(json.loads((HERE/'selector.json').read_bytes()))
    checks, groups, gap = [], [], 0.
    for j in range(5):
        part = []
        for law in LAWS:
            raw, out = map(load, paths(law, j))
            same(raw['seed'], data['seed'][40*j:40*j+40])
            count, spread = score_block(raw, out, linear, checks, law, j)
            gap = max(gap, spread)
            part.append(count)
        groups.append(np.stack(part, axis=1))
    values = np.concatenate(groups)
    dest = HERE/'template_groups.npz'
    if not dest.exists():
        save(dest, seed=data['seed'], keep=data['keep'], E6=values)
    saved = load(dest)
    same(saved['seed'], data['seed'])
    same(saved['keep'], data['keep'])
    same(saved['E6'], values)
    rows = []
    for z, a, panel, c in product(range(2), range(2), PANEL, range(len(CLOCKS))):
        def aggregate(v):
            return int(sum(v[data['keep'], t, a, p, c].sum()
                           for t in (0, 1+z, 3, 4+z) for p in PANEL[panel]))
        count = aggregate(values)
        if panel == 'All':
            assert count >= int(data['lower'][data['keep'], z, a, c].sum())
        rows.append(dict(trial='DC'[z]+'XY'[a], panel=panel, clock=CLOCKS[c], n=aggregate(data['n']),
                         E6=count, E=aggregate(data['loss'][..., 7])//20,
                         J=aggregate(data['loss'][..., 4])//20))
    table('template.csv', rows)
    table('support.csv', checks)
    dump(HERE/'support.json', dict(lock=lock, linear=linear, comparisons=614400*6,
                                   max_energy_gap=gap))
    print('RISK_E6', len(rows), len(checks), gap)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
