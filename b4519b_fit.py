"""Train a phase classifier and a time-reversal shared identity head on legacy fit groups."""
import argparse
from itertools import product
from unittest.mock import patch
import numpy as np

from b4518_core import ROOT, REPO, LAWS, digest, dump, require, scene, same
from b4518_probe import TRAIN, params, api
from b4518p_design import paused_entry
from b4518x_design import SHAPE, flip_one
import b4518d_eyes as dual
from b4519b_reader import angles, evidence, fold

HERE = ROOT/'role'
PLAN = 'aadcb17424331ab374f6c6d7de6fa37945784df63b40b49987a4422ccb49609c'
N = 480*4*2*2*16*2*2


def samples(raw, meter, engine, reverse):
    with patch.object(dual, 'SHAPE', SHAPE), patch.object(dual, 'recipes', flip_one):
        case, look, _, state, past, tail, eyes = dual.prepare(raw, meter, engine)
    i, r, _, _, left, right, world = case
    faults = np.column_stack([left, right])
    start = past['center'][i, r, 4]
    for k, ids in enumerate(look):
        end = tail['center'][ids[:, -1]]
        a, parity = angles(state[i, r, 2], start, end, eyes[ids[:, :3]], bool(k))
        xy = np.stack([start, end], axis=1)
        true = raw['actual'][i, world][:, [4, 10]]
        dot = ((xy[:, :, 1]-xy[:, :, 0])*(true[:, :, 1]-true[:, :, 0])).sum(2)
        assert (dot != 0).all()
        label = (dot[:, 0] < 0) ^ (dot[:, 1] < 0)
        assert (label[::2] != label[1::2]).all()
        # Supervised alignment is used ONLY in training.
        yield dict(near=a[:, 2 if reverse else 0], far=a[:, 1],
                   n_bad=faults == (3 if reverse else 0), f_bad=faults == k+1,
                   late=np.full(len(i), bool(k)), active=np.full(len(i), bool(k) == reverse),
                   target=label ^ parity)


def fit(x, y):
    assert x.shape == (N, 10) and y.shape == (N,)
    rng = np.random.default_rng(451921)
    a, b = rng.normal(0, 10**-.5, (10, 12)), rng.normal(0, 12**-.5, 12)
    moments = [(np.zeros_like(w), np.zeros_like(w)) for w in (a, b)]
    step, losses = 0, []
    for epoch in range(10):
        order = rng.permutation(N)
        loss = 0.
        for begin in range(0, N, 2048):
            ids = order[begin:begin+2048]
            z, target = x[ids], y[ids].astype(float)
            h = np.tanh(z@a)
            s = h@b
            loss += np.logaddexp(0., (1-2*target)*s).sum()
            d = (1/(1+np.exp(np.clip(-s, -40, 40)))-target)/len(ids)
            derivatives = [z.T@((d[:, None]*b)*(1-h*h)), h.T@d]
            step += 1
            lr = .004 if epoch < 7 else .001
            for w, g, (m, v) in zip((a, b), derivatives, moments, strict=True):
                g += 1.e-5*w
                m *= .9
                m += .1*g
                v *= .999
                v += .001*g*g
                w -= lr/(1-.9**step)*m/(np.sqrt(v/(1-.999**step))+1.e-8)
        assert np.isfinite(loss)
        losses.append(float(loss/N))
    return dict(hidden=a.tolist(), weight=b.tolist(), fit_log_loss=losses)


def build():
    assert __debug__ and digest(HERE/'plan.md') == PLAN and require('train') == TRAIN
    meter, engine = params()[-1][0]['meter'], api()
    examples = []
    for law, j in product(LAWS, range(12)):
        raw = scene('fit', law, j)
        if law.startswith('D'):
            raw['entry'] = paused_entry(raw, law.endswith('T'))
            same(raw['entry'], scene('fit', 'F'+law[1:], j)['entry'])
        examples.extend(samples(raw, meter, engine, law.startswith('D')))
        if j == 11:
            print('ROLE_FIT', law, flush=True)
    data = {key:np.concatenate([ex[key] for ex in examples]) for key in examples[0]}
    use = data['active']
    near, far = data['near'], data['far']
    assert near.shape == far.shape == (N, 2) and use.sum() == N//2
    magnitude = np.abs(far).mean(1)
    means = [[float(magnitude[(data['late'] == k) & (use == active)].mean())
              for active in [False, True]] for k in [False, True]]
    assert all(a < b for a, b in means)
    thresholds = np.mean(means, 1).tolist()
    location = [float(np.median(abs(near[~data['n_bad']]))),
                float(np.median(abs(far[use[:, None] & ~data['f_bad']])))]
    plain = fit(evidence(near, far, use, location), data['target'])
    rng = np.random.default_rng(451922)
    alter = np.zeros(N, bool)
    alter[rng.permutation(N)[:N//2]] = True
    offsets = rng.choice([-1., 1.], (N, 2))*rng.uniform(.01, .11, (N, 2))*alter[:, None]
    shift = rng.uniform(-.05, .05, (N, 1))
    a = fold(near+offsets[:, :1]*data['n_bad'])
    b = fold(far+shift*np.sign(far)+offsets[:, 1:]*data['f_bad'])
    trained = fit(evidence(a, b, use, location), data['target'])
    scripts = ['b4519b_fit.py', 'b4519b_reader.py', 'b4518d_eyes.py', 'b4518x_design.py',
               'b4518p_design.py', 'b4518_probe.py']
    dump(HERE/'trained.json', dict(plan=PLAN, source=TRAIN, examples=N, groups=480,
                                   centers=means, thresholds=thresholds, location=location,
                                   Rnet=trained, Plain=plain,
                                   files={s:digest(REPO/s) for s in scripts}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['train', 'repeat'])
    args = ap.parse_args()
    assert (HERE/'trained.json').exists() == (args.command == 'repeat')
    build()
    print('ROLE_WEIGHTS', digest(HERE/'trained.json'))
