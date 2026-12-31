"""Matched disagreement ablation. No held-out image or label enters fitting."""
import argparse
from itertools import product
import numpy as np
from b4514_evidence import readings
from b4518_core import ROOT, TIMES, LAWS, digest, dump, scene, same, require
from b4518_probe import TRAIN, params, api
from b4518_read import packet, features, WIDTH
from b4518p_design import paused_entry
from b4518d_eyes import HERE, MENU, prepare, contrast

PLAN = '85b087cbeb1351c35fc3675baeef5af07f86e824062d551629dac4808fdcb4a3'
N = 480*4*2*2*2*4*4*2*2


def examples(raw, meter, engine):
    case, look, _, state, prefix, tail, single = prepare(raw, meter, engine)
    i, r, _, _, _, _, w = case
    for ids, slots in zip(look, MENU, strict=True):
        obs = packet(raw, prefix, tail, slots, (i, r), ids)
        x, anchor = features(state[i, r], obs['center'], readings(obs, meter), TIMES[slots])
        sep = contrast(single[ids[:, :3]])
        # Training-only target from true entrance and exit correspondences.
        z = raw['actual'][i, w][:, [4, 10]]
        a = obs['center'][:, [4, 8]]
        dot = ((a[:, :, 1]-a[:, :, 0])*(z[:, :, 1]-z[:, :, 0])).sum(-1)
        assert (dot != 0).all()
        truth = (dot[:, 0] < 0) ^ (dot[:, 1] < 0)
        assert (truth[::2] != truth[1::2]).all()
        yield np.column_stack([x, sep]).astype('f4'), (truth ^ anchor).astype('i1')


def dataset():
    assert __debug__ and digest(HERE/'plan.md') == PLAN
    assert require('train') == TRAIN
    meter, engine = params()[-1][0]['meter'], api()
    x, y = np.empty((N, 41), 'f4'), np.empty(N, 'i1')
    pos = 0
    for law, j in product(LAWS, range(12)):
        raw = scene('fit', law, j)
        if law.startswith('D'):
            raw['entry'] = paused_entry(raw, law.endswith('T'))
            same(raw['entry'], scene('fit', 'F'+law[1:], j)['entry'])
        for z, target in examples(raw, meter, engine):
            x[pos:pos+len(z)], y[pos:pos+len(z)] = z, target
            pos += len(z)
        if j % 3 == 2:
            print('FIT_GROUPS', law, 40*(j+1), pos, flush=True)
    assert pos == N and np.isfinite(x).all()
    assert x[:, -3:].min() >= 0 and x[:, -3:].max() <= 1.
    return x, y


def fit(x, y):
    """Original B45.18 optimizer on 41 columns, identical order for both fits."""
    n, p = x.shape
    assert n == N and p == 41 and y.shape == (n,)
    assert x.dtype == np.float32 and np.isin(y, [0, 1]).all()
    moment = np.zeros((p+1, p+1))
    rhs = np.zeros(p+1)
    for j in range(0, n, 8192):
        z = np.column_stack([x[j:j+8192], np.ones(len(x[j:j+8192]))])
        moment += z.T@z
        rhs += z.T@(2*y[j:j+8192]-1)
    mean = moment[-1, :-1]/n
    scale = np.sqrt(np.maximum(np.diag(moment)[:-1]/n-mean**2, 1.e-8))
    adjust = np.diag(np.r_[1/scale, 1.])
    adjust[-1, :-1] = -mean/scale
    penalty = np.diag(np.r_[np.full(p, .002), 0.])
    ridge = np.linalg.solve(adjust.T@moment@adjust/n+penalty, adjust.T@rhs/n)
    # Fit the nonlinear model in single precision. Inference is in float64 for both.
    x -= mean.astype('f4')
    x /= scale.astype('f4')
    rng = np.random.default_rng(451819)
    weights = [(rng.standard_normal((p, WIDTH))/np.sqrt(p)).astype('f4'),
               np.zeros(WIDTH, 'f4'),
               (rng.standard_normal(WIDTH)/np.sqrt(WIDTH)).astype('f4'), np.zeros(1, 'f4')]
    velocity = [np.zeros_like(w) for w in weights]
    square = [np.zeros_like(w) for w in weights]
    step, epoch_losses = 0, []
    for epoch in range(16):
        rate = .003 if epoch < 10 else .001 if epoch < 14 else .0003
        order = rng.permutation(n)
        cost = 0.
        for start in range(0, n, 2048):
            row = order[start:start+2048]
            z, target = x[row], y[row].astype('f4')
            a, b, c, d = weights
            h = np.tanh(z@a+b)
            s = h@c+d[0]
            cost += float(np.logaddexp(0., (1-2*target)*s).sum(dtype='f8'))
            err = (1/(1+np.exp(np.clip(-s, -40, 40)))-target)/len(row)
            e = err[:, None]*c*(1-h*h)
            grad = [z.T@e+.00003*a, e.sum(0), h.T@err+.00003*c, err.sum().reshape(1)]
            step += 1
            for v, u, w, g in zip(velocity, square, weights, grad, strict=True):
                v *= .9
                v += .1*g
                u *= .999
                u += .001*(g*g)
                w -= (rate/(1-.9**step))*v/(np.sqrt(u/(1-.999**step))+1.e-8)
        assert np.isfinite(cost)
        epoch_losses.append(cost/n)
        print('READOUT_EPOCH', epoch+1, round(cost/n, 6), flush=True)
    return dict(mean=mean.tolist(), scale=scale.tolist(), ridge=ridge.tolist(), examples=n,
                mlp=[v.tolist() for v in weights], training_log_loss=epoch_losses,
                parameters=sum(v.size for v in weights))



def train():
    x, y = dataset()
    blank = x.copy()
    blank[:, -3:] = 0.
    fitted = dict(K=fit(blank, y), J=fit(x, y), plan=PLAN, source=TRAIN)
    assert fitted['K']['parameters'] == fitted['J']['parameters'] == 1377
    assert fitted['K']['mean'][:38] == fitted['J']['mean'][:38]
    assert fitted['K']['scale'][:38] == fitted['J']['scale'][:38]
    dump(HERE/'trained.json', fitted)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['train', 'repeat'])
    args = ap.parse_args()
    assert (HERE/'trained.json').exists() == (args.action == 'repeat')
    train()
    print('DUAL_WEIGHTS', digest(HERE/'trained.json'))
