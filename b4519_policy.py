"""Causal decision at pair six. No simulation variables, score labels or future frames."""
import numpy as np

ADDED = ('Q', 'Z', 'L', 'Ord', 'Full', 'I')


def axis(pair):
    xy = np.asarray(pair, dtype=float)
    if xy.shape[-2:] != (2, 2) or not np.isfinite(xy).all():
        raise ValueError('Need two finite measured positions')
    v = xy[..., 1, :]-xy[..., 0, :]
    if (np.linalg.norm(v, axis=-1) <= 1.e-12).any():
        raise ValueError('Undefined axis')
    return np.arctan2(v[..., 1], v[..., 0])


def turns(speed, entry, eyes):
    """Orient both sixth-frame observations by the pre-entry direction."""
    v = np.asarray(speed, dtype=float)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError('Invalid velocity')
    if np.shape(entry) != (len(v), 2, 2) or np.shape(eyes) != (len(v), 2, 2, 2):
        raise ValueError('One entry and a pair of camera observations required')
    delta = (axis(eyes)-axis(entry)[:, None])*np.where(v[:, None] < 0, -1., 1.)
    return (delta+np.pi/2) % np.pi-np.pi/2


def features(t):
    if t.ndim != 2 or t.shape[1] != 2 or not np.isfinite(t).all():
        raise ValueError('Two angles required')
    rev = np.maximum(0., -t)
    pos = np.maximum(0., t)
    return np.column_stack([rev.mean(1), np.abs(rev[:, 1]-rev[:, 0]),
                            np.sin(t[:, 1]-t[:, 0])**2,
                            pos.mean(1), np.abs(pos[:, 1]-pos[:, 0])])


def predict(x, spec):
    return ((x-np.asarray(spec['mean']))/spec['scale'])@spec['weight']+spec['intercept']


def decide(speed, entry, eyes, model):
    t = turns(speed, entry, eyes)
    x = features(t)
    short = predict(x[:, :3], model['I'])
    full = predict(x, model['Full'])
    score = np.column_stack([short, full])
    if not np.isfinite(score).all():
        raise ArithmeticError('Invalid action prediction')
    # A positive early-minus-late cost selects the late schedule, 034.
    late = np.column_stack([x[:, 2] <= .5, (t >= 0).all(1),
                            np.abs(t).mean(1) <= .5, short[:, 0] >= 0,
                            full.sum(1) >= 0, short.sum(1) >= 0])
    return late.astype('i1'), score, t
