"""B45.19b single-paid-packet readout. NumPy only. No environment or file access."""
import numpy as np


def axis(points):
    if points.shape[-2:] != (2, 2) or not np.isfinite(points).all():
        raise ValueError('Two finite detections per image required')
    diff = points[..., 1, :]-points[..., 0, :]
    if (np.linalg.norm(diff, axis=-1) <= 1.e-10).any():
        raise ValueError('Missing axis')
    return np.arctan2(diff[..., 1], diff[..., 0])


def fold(x):
    return (x+np.pi/2) % np.pi-np.pi/2


def angles(speed, start, finish, eyes, late):
    """a from entry, e from exit, and the middle observation from the nearer endpoint."""
    n = len(speed)
    if (speed.shape != (n,) or not np.isfinite(speed).all() or
            start.shape != (n, 2, 2) or finish.shape != start.shape or
            eyes.shape != (n, 3, 2, 2, 2) or type(late) is not bool):
        raise ValueError('Malformed history or unknown schedule')
    f, g = axis(start), axis(finish)
    sign = np.where(speed < 0., -1., 1.)
    t = axis(eyes)
    raw = np.stack([t[:, 0]-f[:, None],
                    g[:, None]-t[:, 1] if late else t[:, 1]-f[:, None],
                    g[:, None]-t[:, 2]], 1)
    return fold(raw*sign[:, None, None]), np.cos(g-f) < 0


def evidence(near, far, use, location):
    """Odd under reversing signs, symmetric under swapping cameras."""
    sn, sf = np.sign(near), np.sign(far)*use[:, None]
    qn = 1/(1+((np.abs(near)-location[0])/.02)**2)
    qf = use[:, None]/(1+((np.abs(far)-location[1])/.02)**2)
    terms = [sn, sn*qn, sn*qn**2, sf, sf*qf, sf*qf**2, sn*qf, sf*qn, sn*qn*qf, sf*qn*qf]
    return np.stack(terms, 2).mean(1)


def phase(ang, late, thresholds):
    z = np.mean(np.abs(ang[:, 1]), axis=1)
    inside = z >= thresholds[int(late)]
    return inside if late else ~inside  # True iff split is in second half.


def branch(ang, late, reverse, location, remove=False):
    near = np.where(reverse[:, None], ang[:, 2], 0. if remove else ang[:, 0])
    return evidence(near, ang[:, 1], reverse == late, location)


def score(x, net):
    hidden, weight = np.asarray(net['hidden']), np.asarray(net['weight'])
    if not (hidden.shape == (10, 12) and weight.shape == (12,)):
        raise ValueError('Wrong network shape')
    # A fixed summation order keeps the sign independent of batch size.
    h = np.tanh(np.einsum('ij,jk->ik', x, hidden, optimize=False))
    return (h*weight).sum(1)


def vote(ang, late, rev, weighted):
    a, b = np.where(rev[:, None], ang[:, 2], ang[:, 0]), ang[:, 1]
    sa = np.sign(a)
    sb = np.sign(b)*(rev == late)[:, None]
    if not weighted:
        return (sa+sb).sum(1)
    certain = (sa*(sa == sb)).sum(1)
    rate = np.pi/1.864
    weights = (sa/(1+((np.abs(a)-.358*rate)/.02)**2)
               + sb/(1+((np.abs(b)-.699*rate)/.02)**2))
    return np.where(certain != 0, certain, weights.sum(1))


def read(speed, start, finish, eyes, late, mask, spec):
    """Same inputs for both rules, the ablations, and the new head, in this order."""
    if mask.shape != (len(speed),) or not np.isin(mask, (1, 2, 3)).all():
        raise ValueError('Unknown protection status')
    ang, parity = angles(speed, start, finish, eyes, late)
    rev = phase(ang, late, spec['thresholds'])
    simple = phase(ang, late, [1., 1.])
    weights = spec['Rnet']
    x = branch(ang, late, rev, spec['location'])
    y = branch(ang, late, ~rev, spec['location'])
    z = branch(ang, late, rev, spec['location'], True)
    primary = score(x, weights)
    values = np.column_stack([vote(ang, late, simple, True), vote(ang, late, rev, False),
                              score(x, spec['Plain']), primary+score(y, weights),
                              score(z, weights), primary])
    if not np.isfinite(values).all():
        raise ArithmeticError('Non-finite readout')
    raw = (values >= 0) ^ parity[:, None]
    final = np.where(mask[:, None] == 3, raw, mask[:, None] == 2)
    return final.astype('i1'), values, np.column_stack([rev, simple])
