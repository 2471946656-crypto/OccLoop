"""One common shutter address. No group labels, masks or response in this API."""
import numpy as np
from b4514_evidence import readings
from b4514_packets import MEASURED, paths
from b4514_rank import choose, geometry, selected
from b4515_rank import costs
from b4515b_policy import response

TARGET = 'split'
ROUTES = [TARGET, 'peak', 'local', 'split_net', 'guard_dp', 'direct', 'anchor',
          'ignore', 'profile', 'root_split', 'median_split', 'root_peak', 'root_anchor']
METHODS = ROUTES + ['dp32', 'dp28']


def separation(row, col, signed, n):
    """Both exits have support and internally unanimous, opposite local signs."""
    orient = np.sign(signed).astype('i1')
    side = col % 2
    low = np.full((n, 2), 2, 'i1')
    high = np.full((n, 2), -2, 'i1')
    np.minimum.at(low, (row, side), orient)
    np.maximum.at(high, (row, side), orient)
    unanimous = (low == high) & (np.abs(low) == 1)
    return np.where(unanimous, low, 0).astype('i1')


def anchor_cost(rate, prediction, address):
    """Profile all eight sign choices at the three unqueried windows analytically."""
    error = (np.abs(rate) - np.abs(prediction))**2
    key = np.arange(len(rate)), address
    error[key] = (rate[key] - prediction[key])**2
    return error.mean(1)


def priority(p, key, energy):
    """Lexicographic decision only. The physical set stays unchanged."""
    best = np.full(len(p['mask']), -np.inf)
    np.maximum.at(best, p['row'], key)
    return choose(p, np.where(key == best[p['row']], energy, np.finfo('f8').max))


def decode(p, z, ties):
    row, col = p['row'], p['col']
    n = len(z)
    fit, root = z[:, 5:, 8], z[:, 5:, 1]
    median = np.median(z[:, 5:, :8], axis=-1)
    address = np.abs(fit).argmax(1)
    focus = address[row]
    expected = p['local']
    signed = expected[np.arange(len(row)), focus]
    exits = separation(row, col, signed, n)
    split = exits[:, 0] * exits[:, 1] == -1
    if ties['bases'][1] != [15, 0, 0.0]:
        raise ValueError('Unexpected DP geometry')
    base = geometry(p, ties['bases'][1])
    weight = 2 * p['scale']
    original, _ = costs(fit[row], expected, col // 8, base, weight)
    ignore, profile = (choose(p, original[k]) for k in ('keep', 'profile'))

    def branch(bit):
        result = {'ignore': ignore, 'profile': profile}

        def evaluate(a, names):
            sign = np.sign(a)
            use = np.any(sign != sign[:, :1], axis=1)
            corrected = response(a, address, bit)
            guarded = np.where(use[:, None], corrected, a)
            dp = base + weight*np.mean((guarded[row] - expected)**2, axis=1)
            direction = np.sign(guarded[np.arange(n), address]) * use
            net = direction[row] * np.sign(p['net'])
            local = direction[row] * np.sign(signed)
            for name in names:
                if name in ('anchor', 'root_anchor'):
                    result[name] = choose(p, base + weight*anchor_cost(corrected[row], expected, focus))
                elif name == 'direct':
                    result[name] = choose(p, base + weight*np.mean((corrected[row] - expected)**2, axis=1))
                elif name == 'guard_dp':
                    result[name] = choose(p, dp)
                elif name in ('peak', 'root_peak'):
                    result[name] = priority(p, net, dp)
                elif name == 'local':
                    result[name] = priority(p, local, dp)
                elif name == 'split_net':
                    result[name] = priority(p, net * split[row], dp)
                elif name in ('split', 'root_split', 'median_split'):
                    result[name] = priority(p, local * split[row], dp)
                else:
                    raise KeyError(name)

        evaluate(fit, ('split', 'peak', 'local', 'split_net', 'guard_dp', 'direct', 'anchor'))
        evaluate(root, ('root_split', 'root_peak', 'root_anchor'))
        evaluate(median, ('median_split',))
        corrected = response(z, address + 5, bit)
        vote = []
        for group, size in [('classic', 32), ('fitted', 28)]:
            assert len(ties[group]) == size
            labels = np.column_stack([choose(p, selected(p, corrected, dict(
                bases=ties['bases'], selected=ties['ties'][j])))[0] for j in ties[group]])
            count = labels.sum(1)
            vote.append(np.where(2*count == size, labels[:, 0], 2*count > size))
        return (np.column_stack([result[k][0] for k in ROUTES] + vote),
                np.column_stack([result[k][1] for k in ROUTES]))

    a, b = branch(0), branch(1)
    return dict(address=address.astype('i1'), signs=exits,
                potential=np.stack([a[0], b[0]], -1).astype('i1'),
                routes=np.stack([a[1], b[1]], -1).astype('i1'))


def policy(obs, model, ties):
    if set(obs) != set(MEASURED):
        raise ValueError('Only measurements for the current packet are allowed')
    p = paths(obs['center'])
    z = readings(obs, model['meter'])
    return dict(**decode(p, z, ties), reading=z, center=obs['center'],
                mask=p['mask'], cuts=p['cuts'], available=p['available'])
