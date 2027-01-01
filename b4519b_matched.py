"""Matched robust geometric template. All six hypotheses on each paid packet."""
import numpy as np
from b4518_schedule import angle, wrap


def matched(speed, start, finish, eyes, late, mask):
    ori = np.where(speed < 0, -1., 1.)
    entry = angle(start)
    step = ori*(angle(finish)-entry)
    size = (wrap(step)+np.pi/2)/.983
    v, u = size.clip(.65, 1.05), size.clip(.80, 1.10)
    z = (angle(eyes)-entry[:, None, None])*ori[:, None, None]
    rate = np.pi/1.864
    predictions = []
    p = .30*v
    q = (.983*v-.388*p)/.595
    for side in [1., -1.]:
        twist = side*rate
        b = side*np.pi/2+.233*p if late else np.full(len(v), .699*twist)
        predictions.append(np.column_stack([np.full(len(v), .358*twist), b,
                                            side*np.pi/2+.983*v-.375*q]))
    for p in [.8+.12*(u-.95), 1.6+.15*(u-.95)]:
        q = (.983*u-.455*p)/.511
        for side in [1., -1.]:
            twist = side*rate
            b = .983*u+.233*twist if late else .983*u-.233*q
            predictions.append(np.column_stack([.358*p, b, .983*u+.574*twist]))
    residual = wrap(z[:, None]-np.stack(predictions, 1)[..., None])
    cost = np.log1p((residual/.02)**2).sum((2, 3))
    chosen = np.argmax(cost <= cost.min(1)[:, None]+1.e-12, axis=1)
    vote = (chosen % 2 == 0) ^ (np.cos(step) < 0)
    return cost, np.where(mask == 3, vote, mask == 2)
