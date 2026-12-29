"""Pre-reply maps for one binary identity and one noisy execution bit."""
import numpy as np
from b4515c_policy import METHODS as DECODERS
from b4515d_policy import FEATURES, METHODS as PREVIOUS, NEW as ORIGINAL, ends, features, infer as prior, sigmoid

MAPS = ['keep', 'flip', 'follow', 'invert']
BRANCH = np.array([[0, 0], [1, 1], [0, 1], [1, 0]], dtype='i1')
PROPOSALS = ['pair', 'open', 'blind', 'bit', 'limited', 'static_pair']
COUNTERFACTUAL = ['anchor0', 'gate_direct', 'gate_anchor0', 'mixed_direct', 'mixed_anchor0']
METHODS = PROPOSALS + COUNTERFACTUAL + PREVIOUS
CELLS = {'all': ['ignore', 'direct', 'anchor0', 'anchor'],
         'gate': ['ignore', 'gate_direct', 'gate_anchor0', 'gate'],
         'mixed': ['ignore', 'mixed_direct', 'mixed_anchor0', 'mixed']}
Q = .05


def contrasts(x, fit):
    """E[(-1)^parity] for each of the two parity events."""
    z = (x - fit['mean'])/fit['scale']
    def head(name):
        w = np.asarray(fit[name]['coef'])
        return 2*sigmoid(w[0]+(w[1:]*z).sum(-1))-1
    return np.stack([head('fixed'), head('follow')], -1)


def margins(means):
    u, v = means[..., 0], (1-2*Q)*means[..., 1]
    return np.stack([u, -u, v, -v], -1)


def rules(score, limited, two, mixed, static_score):
    """Return indices of the chosen maps. All guards depend on X alone."""
    guarded = two & mixed
    pick = np.argmax(score, axis=-1)
    simple = np.argmax(static_score, axis=-1)
    fixed = np.argmax(score[..., :2], axis=-1)
    with_bit = 2 + np.argmax(score[..., 2:], axis=-1)
    alternate = np.take_along_axis(score, limited[..., None], axis=-1)[..., 0]
    restricted = np.where(alternate > score[..., 0], limited, 0)
    proposals = np.stack([pick, pick, fixed, with_bit, restricted, simple], axis=-1)
    enabled = np.stack([two if name == 'open' else guarded for name in PROPOSALS], -1)
    selected = np.where(enabled, proposals, 0).astype('i1')
    gain = np.where(guarded, np.maximum(0., abs(score[..., 2])-abs(score[..., 0]))*.5, 0.)
    return selected, gain


def infer(f, model, old):
    if model['features'] != FEATURES or model['q'] != Q:
        raise ValueError('Unexpected model')
    x, responsive, mixed = features(f)
    prior_decision = prior(f, old)
    base, anchor, _ = ends(f['potential'])
    direct = f['potential'][..., DECODERS.index('direct'), :]
    allowed = ((f['cuts'] & 3) == 0)
    two = allowed[..., ::2].any(-1) & allowed[..., 1::2].any(-1)
    if not allowed.any(-1).all() or not np.isin(base, (0, 1)).all():
        raise ValueError('Missing or empty physical set')
    # Anchor transfers to a bit-dependent map exactly when its two branches differ.
    limited = np.where(responsive, 2 + (anchor[..., 0] ^ base), 0)
    full = contrasts(x, model['full'])
    lean = contrasts(x[..., :19], model['static'])
    choice, gain = rules(margins(full), limited, two, mixed, margins(lean))
    maps = base[..., None, None] ^ BRANCH[choice]

    # A0 assumes the queried window ran as commanded. It uses no returned bit.
    anchor0 = np.repeat(anchor[..., 0:1], 2, axis=-1)
    cells = [anchor0]
    for tag in ('gate', 'mixed'):
        take = prior_decision['admit'][..., ORIGINAL.index(tag), None]
        cells.extend(np.where(take, arm, base[..., None]) for arm in [direct, anchor0])
    table = np.concatenate([maps, np.stack(cells, -2), prior_decision['gated'], f['potential']], -2)
    assert table.shape == base.shape+(len(METHODS), 2)
    assert np.isin(table, (0,1)).all()
    assert np.all(direct[..., 0] == base)
    assert np.all((choice[..., 0] >= 2) == (gain > 0))
    return dict(choice=choice, moments=np.stack([full, lean], -2), gain=gain,
                accept=prior_decision['admit'], table=table.astype('i1'))
