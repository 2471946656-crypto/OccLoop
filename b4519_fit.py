"""Fit two small cost differences on the original training images only."""
import argparse
from hashlib import sha256
from itertools import product
import json
from unittest.mock import patch

import numpy as np
import b4518d_eyes as eyes
from b4514_evidence import readings
from b4518_core import ROOT, REPO, TIMES, LAWS, digest, dump, scene, same, require
from b4518_probe import TRAIN, params, api
from b4518_read import packet, answers, features
from b4518p_design import paused_entry
from b4518x_design import SHAPE, flip_one
import b4519_policy as policy

PLAN = 'fa0e62f8264f50432ba720eeffd21bbe1523844df0f641199023422b43db784e'
WEIGHTS = 'd05a6f45b25a8e6b0a3341c89f2c256bf9a485e0d9ecfbca69275c39b6bad8e5'
HERE = ROOT/'risk'
N = 480*4*2*2*16*2


def ridge(x, y):
    if x.ndim != 2 or y.shape != (len(x), 2) or not np.isfinite(x).all():
        raise ValueError('Invalid training data')
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1.e-4)
    a = (x-mu)/sd
    b = y.mean(0)
    gram = a.T@a/len(x)+.01*np.eye(x.shape[1])
    weight = np.linalg.solve(gram, a.T@(y-b)/len(x))
    intercept = b-a.mean(0)@weight
    fit = dict(mean=mu.tolist(), scale=sd.tolist(), weight=weight.tolist(),
               intercept=intercept.tolist())
    residual = policy.predict(x, fit)-y
    # Cross-check the normal equations, including the unpenalized intercept.
    assert abs(residual.mean(0)).max() < 1.e-10
    assert abs(a.T@residual/len(x)+.01*weight).max() < 1.e-10
    return fit


def examples(raw, meter, engine, head):
    with patch.object(eyes, 'SHAPE', SHAPE), patch.object(eyes, 'recipes', flip_one):
        case, lookup, _, state, past, tail, each = eyes.prepare(raw, meter, engine)
    i, r, _, arm, _, _, w = case
    assert not arm.any()
    same(lookup[0, :, 0], lookup[1, :, 0])
    t = policy.turns(state[i, r, 2], past['center'][i, r, 4], each[lookup[0, :, 0]])
    costs = []
    for idx, slots in zip(lookup, eyes.MENU, strict=True):
        obs = packet(raw, past, tail, slots, (i, r), idx)
        x, anchor = features(state[i, r], obs['center'], readings(obs, meter), TIMES[slots])
        x = np.column_stack([x, eyes.contrast(each[idx[:, :3]])])
        free = np.full(len(i), 3)
        p, margin = answers(x, anchor, free, head)
        # Only offline training uses these simulation correspondences.
        z = raw['actual'][i, w][:, [4, 10]]
        xy = obs['center'][:, [4, 8]]
        dot = ((xy[:, :, 1]-xy[:, :, 0])*(z[:, :, 1]-z[:, :, 0])).sum(2)
        assert (dot != 0).all()
        truth = (dot[:, 0] < 0) != (dot[:, 1] < 0)
        assert (truth[::2] != truth[1::2]).all()
        wrong = p[:, 1, 0] != truth
        high = abs(margin[:, 1]) >= np.log(19.)
        costs.append(np.column_stack([wrong, wrong & high]).astype('i1'))
    return policy.features(t), costs[0]-costs[1]


def train():
    assert __debug__ and digest(HERE/'plan.md') == PLAN
    assert require('train') == TRAIN and digest(ROOT/'dual/trained.json') == WEIGHTS
    head = json.loads((ROOT/'dual/trained.json').read_bytes())['J']
    meter, engine = params()[-1][0]['meter'], api()
    x, y, parts = [], [], []
    for law, j in product(LAWS, range(12)):
        raw = scene('fit', law, j)
        if law.startswith('D'):
            raw['entry'] = paused_entry(raw, law.endswith('T'))
            same(raw['entry'], scene('fit', 'F'+law[1:], j)['entry'])
        a, b = examples(raw, meter, engine, head)
        parts.append(sha256(a.astype('<f8').tobytes()+b.tobytes()).hexdigest())
        x.append(a)
        y.append(b)
        if j % 4 == 3:
            print('RISK_FIT_BLOCKS', law, j+1, flush=True)
    x, y = np.concatenate(x), np.concatenate(y)
    assert x.shape == (N, 5) and y.shape == (N, 2) and np.isin(y, [-1, 0, 1]).all()
    model = dict(I=ridge(x[:, :3], y), Full=ridge(x, y), rows=N, plan=PLAN,
                 columns=['ordinary', 'high_wrong'], training=TRAIN, reader=WEIGHTS,
                 ordered_features_and_targets=parts,
                 programs={p:digest(REPO/p) for p in ['b4519_policy.py', 'b4519_fit.py']})
    dump(HERE/'selector.json', model)
    print('RISK_MODEL', digest(HERE/'selector.json'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['train', 'repeat'])
    args = ap.parse_args()
    assert (HERE/'selector.json').exists() == (args.mode == 'repeat')
    train()
