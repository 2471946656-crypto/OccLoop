"""Conflict-only reader for a paid packet, with the same binary reply as the DP.

No access to the simulator, fault times, retrieval indices or identity labels.
Array order used internally is near left, near right, far left, far right.
"""
import numpy as np
from b4519d_features import axis, fold, EYE, RATE, LAG
from b4519b_reader import angles

HEADS = ['M8', 'Fixed', 'Cap', 'Diag', 'Solo', 'NoRef', 'NoCo', 'Blind', 'Joint']
STATES = np.arange(5)
PRIOR = np.array([.5, .125, .125, .125, .125])
TAU2 = (.008**2+.008*.105+.105**2)/3
CAMS = np.tile(EYE, 2)


def template(speed, start, finish, eyes, late, mask):
    """Privileged control. Enumerate the new motion family without reading its instance."""
    direction = np.where(speed < 0., -1., 1.)
    first = axis(start)
    total = (axis(finish)-first)*direction
    value = (fold(total)+np.pi/2)/.983
    u, v = value.clip(.8, 1.1), value.clip(.65, 1.05)
    pf = .54*v
    qf = (.983*v-.368*pf)/.615
    pd = 1.38+1.4*(u-.95)
    qd = (.983*u-.423*pd)/.543
    observed = (axis(eyes)-first[:, None, None])*direction[:, None, None]
    predictions = []
    for second in (False, True):
        for skip in (0., .016):
            for sign in (1., -1.):
                rate = sign*np.pi/(2*(.932+skip))
                if second:
                    a = .358*pd
                    b = .983*u+(.233*rate if late else -.233*qd)
                    e = .983*u+(.574+skip)*rate
                else:
                    a = np.full(len(v), .358*rate)
                    b = sign*np.pi/2+.233*pf if late else np.full(len(v), (.699+skip)*rate)
                    e = sign*np.pi/2+.983*v-.375*qf
                predictions.append(np.stack([a, b, e], 1))
    delta = fold(observed[:, None]-np.stack(predictions, 1)[..., None])
    cost = np.log1p((delta/.02)**2).sum((2, 3))
    chosen = np.argmax(cost <= cost.min(1)[:, None]+1.e-12, axis=1)
    result = (chosen % 2 == 0) ^ (np.cos(total) < 0.)
    return np.where(mask == 3, result, mask == 2).astype('i1')


def signal(spec, name):
    if name == 'Fixed':
        return dict(still=np.eye(7)[3], moving=np.r_[np.eye(7)[3], -1.],
                    view=.02**2, reference=.02**2/2, tilt=.003**2)
    if name not in HEADS[1:]:
        raise ValueError('Unknown reader')
    return spec['Cap' if name == 'Cap' else 'Joint']


def residuals(speed, origin, views, signs, polar, late, pars, solo):
    ref = origin[..., 0]+(origin[..., 1:]*pars['still']).sum(-1)
    if not solo:
        ref = ref[:, :1]+.5*fold(ref[:, 1:]-ref[:, :1])
    w = np.asarray(pars['moving'])
    moved = views[..., 0]+(views[..., 1:]*w[:-1]).sum(-1)
    orientation = np.where(speed < 0., -1., 1.)
    spin = signs*orientation[:, None, None]
    inverted = STATES[:, None] == np.array([3 if late else 1, 2])
    offset = LAG*spin*EYE*polar[..., None]
    rotation = moved[:, None]+(w[-1]*offset[:, None])*(1-2*inverted)[None, :, :, None]
    step = (rotation-ref[:, None, None])*orientation[:, None, None, None]*(-1 if late else 1)
    ideal = RATE*signs*np.array([.358, .699])[None, :, None]
    return fold(step-ideal[:, None]).reshape(len(speed), 5, 4)


def covariances(p, mode, bad):
    """Marginalize the shared reference, opposite rig rotations and uncertain fault coupling."""
    if mode == 'Solo':
        return [np.eye(2)*p['view']+p['solo']+TAU2*np.diag(bad)]
    base = np.eye(4)*p['view']+p['tilt']*np.outer(CAMS, CAMS)
    base += p['reference']*(np.eye(4) if mode == 'NoRef' else 1.)
    diagonal = base+TAU2*np.diag(bad)
    if mode == 'Diag':
        return [np.diag(np.diag(diagonal))]
    matrices = [diagonal]
    if bad[0] == bad[1] and mode != 'NoCo':
        matrices.append(base+TAU2*np.outer(bad, bad))
    return matrices


def loglike(errors, matrices):
    terms = []
    for matrix in matrices:
        sign, det = np.linalg.slogdet(matrix)
        if sign != 1:
            raise ArithmeticError('Invalid covariance')
        precision = np.linalg.inv(matrix)
        z = np.einsum('ijk,kl,ijl->ij', errors, precision, errors, optimize=False)
        terms.append(-.5*(z+det))
    return np.logaddexp.reduce(terms, axis=0)-np.log(len(terms))


def score(mode, params, residual, signs, address):
    # The two columns give the counterfactual answers for the queried bit.
    if not np.isin(address, range(4)).all():
        raise ValueError('Invalid query ordinal')
    expected = (address[:, None]+1 == STATES)
    weights = np.log(PRIOR[None, :, None]*np.where(
        expected[..., None] == np.arange(2), .95, .05))
    if mode == 'Blind':
        weights = np.broadcast_to(np.log(PRIOR)[None, :, None], weights.shape)
    result = np.empty((len(signs), 2))
    pattern = 2*(signs[:, 0, 0] > 0)+(signs[:, 0, 1] > 0)
    for key in range(4):
        pick = np.flatnonzero(pattern == key)
        if not len(pick):
            continue
        sign = signs[pick[0]].reshape(4)
        likelihoods = []
        for target in (1, -1):
            bad = (sign != target).astype(float)
            groups = [[0, 2], [1, 3]] if mode == 'Solo' else [[0, 1, 2, 3]]
            total = np.zeros((len(pick), 2))
            for cols in groups:
                models = covariances(params, mode, bad[cols])
                value = loglike(residual[pick][:, :, cols], models)
                total += np.logaddexp.reduce(value[..., None]+weights[pick], axis=1)
            likelihoods.append(total)
        result[pick] = likelihoods[0]-likelihoods[1]
    if not np.isfinite(result).all():
        raise ArithmeticError('Nonfinite evidence')
    return result


def decisions(speed, start, finish, eyes, late, mask, v, layer, origin, views, polar, address, spec):
    """All inputs refer to a single paid schedule. Motion and camera choices stay fixed."""
    n = len(speed)
    if (origin.shape != (n, 2, 8) or views.shape != (n, 2, 2, 8) or
            polar.shape != (n, 2) or not np.isin(polar, [-1, 1]).all() or
            not np.isin(layer, range(4)).all() or not np.isin(mask, [1, 2, 3]).all()):
        raise ValueError('Malformed conflict packet')
    old = template(speed, start, finish, eyes, late, mask)
    result = np.broadcast_to(v[:, None, None], (n, len(HEADS), 2)).astype('i1', copy=True)
    result[:, 0] = old[:, None]
    log_ratio = np.zeros((n, len(HEADS)-1, 2))
    select = layer == 2
    if select.any():
        angle, parity = angles(speed[select], start[select], finish[select], eyes[select], late)
        signs = np.sign(angle[:, [2 if late else 0, 1]])
        if not (signs[:, 0]*signs[:, 1] == -1).all():
            raise ValueError('Not a two-camera conflict')
        if not (abs(angle[:, 1]).mean(1) >= 1.).all():
            raise ValueError('No second directional measurement')
        for j, mode in enumerate(HEADS[1:]):
            p = signal(spec, mode)
            z = residuals(speed[select], origin[select], views[select], signs,
                          polar[select], late, p, mode == 'Solo')
            value = score(mode, p, z, signs, address[select])
            log_ratio[select, j] = value
            pick = np.where(abs(value) <= 1.e-8, v[select, None], (value > 0.) ^ parity[:, None])
            result[select, 1+j] = np.where(mask[select, None] == 3, pick, mask[select, None] == 2)
    if not (mask[:, None, None] & (1 << result)).all():
        raise ArithmeticError('Prediction outside protected set')
    return result, log_ratio
