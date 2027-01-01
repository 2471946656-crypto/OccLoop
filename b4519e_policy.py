"""Risk prediction for the one discretionary stereo pair. No simulator imports."""
import numpy as np
from b4519c_policy import clean, moved, NEAR
from b4519e_meter import RATE, NBINS, cells, features

ADDED = ['Mean', 'Peak', 'Gap', 'Pair', 'Pooled', 'Open', 'Shield']


def continuous(turn):
    """Exactly the old A6 displaced density, against a continuous speed grid."""
    hazard = (.5*(moved(turn-NEAR)+moved(turn+NEAR))).prod(1)
    total = np.zeros(len(turn))
    largest = np.zeros_like(total)
    for p in np.linspace(.72, RATE, 65):
        density = 2.*clean(turn-.358*p).prod(1)
        total += density
        largest = np.maximum(largest, density)
    return np.column_stack([hazard < total/65., hazard < largest])


def counts(model):
    """Integer sufficient statistics, in twice the per-panel counts."""
    raw = np.array(model['events'], dtype='i8')
    if (raw.shape != (3, NBINS, 3) or raw.min() < 0 or
            (raw[:, :, 1:].sum(2) > raw[:, :, 0]*20).any()):
        raise ValueError('Invalid training counts')
    a = raw[0]+raw[1]
    b = raw[0]+raw[2]
    return np.stack([a*2, b*2, a+b], axis=1)


def risks(model):
    v = counts(model)
    return v[:, :, 1:]/(20.*(v[:, :, 0:1]+4))


def allow(model, penalty):
    v = counts(model)
    return v[:, :, 1] > penalty*v[:, :, 2]


def region(x, tau, delta=0):
    return (x[:, 0] >= 1000*tau) & (x[:, 1] >= 1000*delta) & (x[:, 2] <= 120000)


def decisions(turn, speed, entry, current, polarity, optical, model):
    z, x = features(turn, speed, entry, current, polarity, optical)
    box = cells(x)
    params = model['selected']
    a, b, s = [params[k] for k in ('Gap', 'Pair', 'Shield')]
    pos = allow(model, s['penalty'])[box]
    both = pos[:, :2].all(1)
    limit = region(x, s['tau'])
    advance = np.column_stack([region(x, a['tau']), region(x, b['tau'], b['delta']),
                               limit & pos[:, 2], both, limit & both])
    late = z[:, None] & np.column_stack([continuous(turn), ~advance])
    return late.astype('i1'), z, x, box.astype('u1')
