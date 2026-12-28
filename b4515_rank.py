"""Frozen angular DP, a latent timing reversal, and matched B45.14 controls.

No fault flags or group fields are accepted by this module. One output per
nine-window observation. All directional comparisons share the physical mask.
"""
import numpy as np
from b4514_evidence import readings
from b4514_packets import paths, MEASURED
from b4514_rank import choose, selected, geometry, components, predict_rank
from b4514_ties import vote

KINDS = ('keep', 'profile', 'trim', 'majority')
EXTRA = ('drop', 'delete', 'omitted_profile')
METHODS = (['position', 'learned', 'skip_net'] +
           [q + '_' + k for q in ('classic', 'fit') for k in KINDS] +
           ['fit_' + k for k in EXTRA] + ['classic_vote', 'fit_vote'])
TARGET = 'fit_profile'
PRIMARY = ['fit_keep', 'classic_profile', 'classic_vote', 'fit_vote',
           'classic_trim', 'fit_trim', 'classic_majority', 'fit_majority']


def costs(a, b, skipped, base, weight):
    """Rates a are read from input, b are path predictions at the same instants.

    Reversing one sign changes its squared error by exactly 4*a*b.
    The last axis is ordered [0.75, 1, 1.25, 2] seconds. Both colorless
    image meters have the same geometric and directional scaling.
    """
    idx = np.arange(len(a))
    sq = (a - b)**2
    total = sq.sum(1)
    delta = 4 * a * b
    best = delta.argmin(1)
    change = delta[idx, best]
    fault = np.where(change < 0., best + 1, 0).astype('i1')
    left = total - sq[idx, skipped]
    adjusted = {
        'keep': total / 4,
        'profile': (total + np.minimum(change, 0.)) / 4,
        'trim': (total - sq.max(1)) / 3,
        'drop': left / 3,
        'delete': left / 4,
        'omitted_profile': (total + np.minimum(delta[idx, skipped], 0.)) / 4,
    }
    return {name: base + weight * v for name, v in adjusted.items()}, fault


def major_cost(p, a, energy):
    """Sign majority over the four readings, frozen keep DP as secondary key."""
    key = np.sign(p['net']) * np.sign(a).sum(1)
    best = np.full(len(p['mask']), -np.inf)
    np.maximum.at(best, p['row'], key)
    return np.where(key == best[p['row']], energy, np.finfo('f8').max)


def infer(obs, model, ties):
    if set(obs) != set(MEASURED):
        raise ValueError('Only measured centers, angular differences, quality, command and width')
    p = paths(obs['center'])
    z = readings(obs, model['meter'])
    answers, routes, guesses = {}, {}, {}

    def pick(label, values):
        answers[label], routes[label] = choose(p, values)

    pick('position', geometry(p, model['geo']['best']))
    for name, tag, skip in [('learned', 'learned', False), ('skip_net', 'skip_meter', True)]:
        pick(name, predict_rank(components(p, z, skip), model[tag]))
    config = ties['bases'][1]
    if config != [15, 0, 0.0] or ties['ties'][0] != [1, 1, 0, 0, 2., 0] or (
            ties['ties'][ties['fitted'][0]] != [1, 8, 0, 0, 2., 0]):
        raise ValueError('Changed baseline geometry')
    base = geometry(p, config)
    for q, meter in [('classic', 1), ('fit', 8)]:
        a = z[p['row'], 5:, meter]
        energies, flip = costs(a, p['local'], p['col'] // 8, base, 2 * p['scale'])
        energies['majority'] = major_cost(p, a, energies['keep'])
        for kind in KINDS + (EXTRA if q == 'fit' else ()):
            pick(q + '_' + kind, energies[kind])
        route = routes[q + '_profile']
        col = p['index'][np.arange(len(route)), route.clip(min=0)]
        guesses[q] = np.r_[flip, np.int8(-1)][col]

    # Every tied configuration fixed before B45.14 evaluation gets the same inputs.
    table = np.column_stack([choose(p, selected(p, z, dict(bases=ties['bases'], selected=c)))[0]
                             for c in ties['ties']])
    for name, group in [('classic', 'classic'), ('fit', 'fitted')]:
        ix = ties[group]
        np.testing.assert_array_equal(table[:, ix[0]], answers[name + '_keep'])
        answers[name + '_vote'] = vote(table, ix)
    return dict(answers=np.column_stack([answers[k] for k in METHODS]),
                routes=np.column_stack([routes[k] for k in METHODS[:-2]]),
                timing=np.column_stack([guesses['classic'], guesses['fit']]),
                reading=z, cuts=p['cuts'], mask=p['mask'], available=p['available'])
