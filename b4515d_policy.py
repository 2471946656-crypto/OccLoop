"""Pre-reply information-value model. No physical labels or logs enter inference."""
import numpy as np
from b4515c_policy import METHODS as PRIOR

FIELDS = ('reading', 'center', 'cuts', 'signs', 'potential')
DECODERS = ('anchor', 'direct', 'guard_dp', 'root_anchor', 'peak', 'split', 'dp32', 'dp28')
STATIC = ([f'abs_rate_{t}' for t in range(4)] + [f'meter_spread_{t}' for t in range(4)] +
          [f'axis_alignment_{t}' for t in range(4)] + [f'sign_product_{t}' for t in range(3)] +
          ['routes_same', 'routes_other', 'local_separation', 'profile_dissent'])
BRANCH = [f'{name}_changes_{bit}' for name in DECODERS for bit in range(2)]
FEATURES = STATIC + BRANCH
HEADS = ['gate', 'static', 'branches']
PREDICTORS = HEADS + ['constant']
NEW = HEADS + ['responsive', 'mixed']
METHODS = NEW + PRIOR


def inputs(d):
    return {k: d[k] for k in FIELDS}


def columns(tag):
    return {'gate': list(range(len(FEATURES))), 'static': list(range(len(STATIC))),
            'branches': list(range(len(STATIC), len(FEATURES)))}[tag]


def ends(p):
    passive = p[..., PRIOR.index('ignore'), :]
    assert (passive[..., 0] == passive[..., 1]).all()
    anchor = p[..., PRIOR.index('anchor'), :]
    return passive[..., 0], anchor, anchor[..., 0] != anchor[..., 1]


def features(f):
    if set(f) != set(FIELDS):
        raise ValueError('Only measurements and pre-reply DP outputs')
    b, _, active = ends(f['potential'])
    g = f['reading'][..., 5:, :]
    v = g[..., 8]
    s = np.sign(v)
    z = f['center'][..., 4:, 1, :] - f['center'][..., 4:, 0, :]
    z = z / np.maximum(1e-12, np.linalg.norm(z, axis=-1, keepdims=True))
    axis = abs((z[..., :-1, :]*z[..., 1:, :]).sum(-1))
    valid = (f['cuts'] & 3) == 0
    same = (np.arange(24) % 2) == b[..., None]
    counts = [(valid & same).sum(-1), (valid & ~same).sum(-1)]
    separate = f['signs'].prod(-1) == -1
    profile = f['potential'][..., PRIOR.index('profile'), 0] != b
    passive = [abs(v), g[..., :8].std(-1), axis, s[..., :-1]*s[..., 1:],
               np.stack([*counts, separate, profile], -1)]
    steps = [f['potential'][..., PRIOR.index(name), :] != b[..., None] for name in DECODERS]
    x = np.concatenate(passive + steps, axis=-1)
    assert x.shape == (*active.shape, len(FEATURES)) and np.isfinite(x).all()
    return x, active, np.ptp(s, axis=-1) > 0


def sigmoid(t):
    return np.exp(-np.logaddexp(0., -t))


def infer(f, model):
    x, responsive, mixed = features(f)
    b, a, _ = ends(f['potential'])
    if model['features'] != FEATURES:
        raise ValueError('Changed feature order')
    predictions, flags = [], []
    for name in HEADS:
        est = model['fits'][name]
        z = (x[..., columns(name)] - est['mean']) / est['scale']
        def head(tag):
            w = np.asarray(est[tag]['coef'])
            return sigmoid(w[0] + (z*w[1:]).sum(-1))
        p, c = head('switch'), head('correct')
        predictions.append(np.stack([p*c, p*(1-c), 1-p], axis=-1))
        flags.append(responsive & (c > .5))
    predictions.append(np.broadcast_to(model['constant'], (*b.shape, 3)))
    prob = np.stack(predictions, axis=-2)
    prob[~responsive] = [0., 0., 1.]
    admit = np.stack([*flags, responsive, responsive & mixed], axis=-1)
    decisions = np.where(admit[..., None], a[..., None, :], b[..., None, None])
    return dict(forecast=prob, admit=admit, gated=decisions.astype('i1'))
