"""An address and two potential answers, before reading any execution record."""
import numpy as np
from b4514_packets import MEASURED, paths
from b4514_evidence import readings
from b4514_rank import geometry, choose, selected
from b4515_rank import costs

TARGET = 'query'
FIXED = ['fixed_075', 'fixed_100', 'fixed_125', 'fixed_200']
TESTS = ['ignore', *FIXED, 'root', 'median', 'root_vote', 'peak', 'repair']
METHODS = [TARGET, *TESTS, 'fit_vote', 'always', 'tied', 'profile', 'root_same', 'sham']
VOTES = ('root_vote', 'fit_vote')


def addresses(z):
    """All queries use only the measurements for the current packet."""
    conventional = z[:, 5:, :8]
    meters = {'fit': z[:, 5:, -1], 'root': z[:, 5:, 1],
              'median': np.median(conventional, axis=-1)}
    denominator = 1. + np.std(conventional, axis=-1)
    address = {k: (np.abs(v) / denominator).argmax(1) for k, v in meters.items()}
    address['peak'] = abs(meters['fit']).argmax(1)
    return meters, address


def response(z, query, flag):
    """One address per input. Flip the selected measurement iff the bit is 1."""
    a = z.copy()
    factor = np.broadcast_to(1. - 2. * np.asarray(flag), (len(z),))
    a[np.arange(len(z)), query] *= factor.reshape(len(z), *([1] * (z.ndim - 2)))
    return a


def ranked(p, a, query, gate, base, weight):
    """Prefer angular sign agreement for active gates; use ordinary DP as tie break."""
    rows = p['row']
    signed = np.sign(a[np.arange(len(a)), query]) * gate
    key = signed[rows] * np.sign(p['net'])
    top = np.full(len(a), -np.inf)
    np.maximum.at(top, rows, key)
    g = base + weight * np.mean((a[rows] - p['local'])**2, axis=1)
    return choose(p, np.where(key == top[rows], g, np.finfo('f8').max))


def policy(obs, model, ties):
    if set(obs) != set(MEASURED):
        raise ValueError('Measured single-packet fields only')
    p = paths(obs['center'])
    z = readings(obs, model['meter'])
    n = len(z)
    meters, ix = addresses(z)
    if ties['bases'][1] != [15, 0, 0.0]:
        raise ValueError('Unexpected DP cost')
    base = geometry(p, ties['bases'][1])
    weight = 2 * p['scale']
    zero = np.zeros(n, dtype=bool)
    one = np.ones(n, dtype=bool)
    query, answers, routes = {}, {}, {}

    def register(name, address, pair):
        query[name] = address
        answers[name] = np.stack([out[0] for out in pair], 1)
        routes[name] = np.stack([out[1] for out in pair], 1)

    def decide(name, address, source='fit', mode='guard'):
        rate = meters[source]
        sign = np.sign(rate)
        if mode == 'guard':
            use = np.any(sign != sign[:, :1], axis=1)
        elif mode == 'tied':
            use = sign.sum(1) == 0
        elif mode == 'always':
            use = one
        elif mode == 'repair':
            use = zero
        else:
            raise ValueError(mode)
        result = []
        for reply in (0, 1):
            act = one if mode == 'repair' else use
            adjusted = response(rate, address, reply * act)
            result.append(ranked(p, adjusted, address, use, base, weight))
        register(name, address, result)

    proposal = ix['fit']
    decide(TARGET, proposal)
    for j, name in enumerate(FIXED):
        decide(name, np.full(n, j))
    for tag in ('root', 'median'):
        decide(tag, ix[tag], tag)
    decide('peak', ix['peak'])
    for mode in ('repair', 'always', 'tied'):
        decide(mode, proposal, mode=mode)
    decide('root_same', proposal, 'root')
    cost, _ = costs(meters['fit'][p['row']], p['local'], p['col']//8, base, weight)
    for name, variant in [('ignore', 'keep'), ('profile', 'profile'), ('sham', 'keep')]:
        result = choose(p, cost[variant])
        register(name, proposal, (result, result))

    # A vote gets one address and one shared reply, never per-member readouts.
    for name, indices, address in [('root_vote', ties['classic'], ix['root']),
                                    ('fit_vote', ties['fitted'], proposal)]:
        query[name] = address
        output = []
        for reply in (0, 1):
            corrected = response(z, address + 5, reply)
            table = np.column_stack([choose(p, selected(p, corrected, dict(
                bases=ties['bases'], selected=ties['ties'][j])))[0] for j in indices])
            count = table.sum(1)
            output.append(np.where(2*count == len(indices), table[:, 0], 2*count > len(indices)))
        answers[name] = np.stack(output, 1)
    return dict(address=np.stack([query[k] for k in METHODS], 1).astype('i1'),
                potential=np.stack([answers[k] for k in METHODS], 1).astype('i1'),
                routes=np.stack([routes[k] for k in METHODS if k not in VOTES], 1).astype('i1'),
                center=obs['center'], reading=z, available=p['available'], cuts=p['cuts'], mask=p['mask'])


def answer(decision, bit):
    """Execute one observed reply per method. Both arrays have shape [packets, methods]."""
    bit = np.asarray(bit)
    if bit.shape != decision['address'].shape or not np.isin(bit, [0, 1]).all():
        raise ValueError('One binary response per requested address')
    return np.take_along_axis(decision['potential'], bit.astype(int)[..., None], axis=-1)[..., 0]
