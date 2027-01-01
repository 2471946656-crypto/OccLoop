"""Reconstruct the shifted-motion comparator and every conditional answer independently."""
import numpy as np
from b4518_core import same
from b4518d_audit import axis, gap
from b4519b_check import grouped
from b4519c_check import I, R, M, ROW, sources, risk, review
from b4519d_optics import mod, RATE, LAG

NAMES = ['M8', 'Fixed', 'Cap', 'Diag', 'Solo', 'NoRef', 'NoCo', 'Blind', 'Joint']


def check_template(out, k, start, end, eyes, spin):
    """Build complex orientations directly, on the unit circle."""
    rotation = np.where(spin == 1, end/start, start/end)
    speed = (np.angle(rotation**2)/2+np.pi/2)/.983
    u, v = np.clip(speed, .8, 1.1), np.clip(speed, .65, 1.05)
    a, d = .05+1.4*u, .54*v
    b = (.983*u-.423*a)/.543
    e = (.983*v-.368*d)/.615
    y = eyes/start[:, None, None]
    values = []
    for phase in (0, 1):
        for n in (0., .016):
            w = np.pi/(1.864+2*n)
            for branch in (1, -1):
                r = w*branch
                if phase:
                    p = a*(.375-.017)
                    q = .983*u+.233*(r if k else -b)
                    z = .983*u+branch*np.pi/2-.358*r
                else:
                    p = u*0+.358*r
                    q = branch*np.pi/2+(.233*d if k else -.233*r)
                    z = branch*np.pi/2+.983*v-.375*e
                pred = np.exp(1j*spin[:, None]*np.column_stack(np.broadcast_arrays(p, q, z)))
                residual = np.angle((y/pred[..., None])**2)/2
                values.append(np.log((1+(50*residual)**2).prod((1, 2))))
    a = np.array(values)
    winner = np.full(len(I), -1)
    for index in reversed(range(8)):
        take = (a[index] <= a.min(0)+1.e-12)
        winner[take] = index % 2
    assert (winner >= 0).all()
    expected = (winner == 0) ^ (rotation.real < 0)
    mask = out['mask'][:, k]
    return np.where(mask == 3, expected, mask-1)


def settings(spec, key):
    if key != 'Fixed':
        return spec['Cap' if key == 'Cap' else 'Joint']
    return dict(moving=[0, 0, 0, 1, 0, 0, 0, -1], still=[0, 0, 0, 1, 0, 0, 0],
                view=4.e-4, reference=2.e-4, tilt=9.e-6)


def covars(p, key, wrong):
    """Factor construction. Each column represents an independent latent source."""
    n = len(wrong)
    sigma = np.sqrt((.105**3-.008**3)/(3*(.105-.008)))
    a = [np.eye(n)*np.sqrt(p['view'])]
    if n == 2:
        a.append(np.full((n, 1), np.sqrt(p['solo'])))
    else:
        a.append(np.sqrt(p['reference'])*(np.eye(n) if key == 'NoRef' else np.ones((n, 1))))
        a.append(np.sqrt(p['tilt'])*np.array([[1., -1., 1., -1.]]).T)
    components = [np.eye(n)[:, wrong]]
    if n == 4 and key not in ['NoCo', 'Diag'] and np.ptp(np.flatnonzero(wrong)//2) == 0:
        components.append(wrong[:, None])
    for item in components:
        mat = np.hstack([*a, sigma*item])
        if key == 'Diag':
            yield np.diag(np.linalg.norm(mat, axis=1))
        else:
            yield np.linalg.cholesky(mat@mat.T)


def evidence(residual, factors, reply):
    kernels = []
    for l in factors:
        u = np.linalg.solve(l, residual.reshape(-1, len(l)).T)
        kernels.append(-.5*np.square(u).sum(0).reshape(len(residual), 5)-np.log(l.diagonal()).sum())
    peak = np.stack(kernels, axis=2).max((1, 2))
    marginal = sum(np.exp(x-peak[:, None]) for x in kernels)/len(kernels)
    return peak[:, None]+np.log((marginal[..., None]*reply).sum(1))


def evaluate(name, spec, spin, sign, k, fixed, active, polar, address):
    p = settings(spec, name)
    anchor = fixed[:, :, 0]+fixed[:, :, 1:]@p['still']
    if name != 'Solo':
        anchor = np.angle(np.exp(2j*anchor).mean(1))[:, None]/2
    phi = active[..., 0]+active[..., 1:]@p['moving'][:-1]
    rows = np.arange(len(phi))
    sign = sign.reshape(-1, 4)
    # Five distinct possibilities for execution. Reverse a request, not a physical timestamp.
    mass, offsets = [], []
    slots = [3 if k else 1, 2]
    for status, weight in enumerate([4., 1., 1., 1., 1.]):
        f = polar*(1.-2.*(np.array(slots) == status))
        lag = np.stack([f, -f], -1).reshape(-1, 4)*sign*spin[:, None]*LAG
        angle = (phi-anchor[:, None]).reshape(-1, 4)+lag*p['moving'][-1]
        sample = (1-2*k)*angle*spin[:, None]
        offsets.append(mod(sample-sign*RATE*np.array([.358, .358, .699, .699])))
        true = (address == status-1)
        weights = np.ones((len(phi), 2))*weight/8
        if name != 'Blind':
            weights[rows, true.astype(int)] *= .95
            weights[rows, (~true).astype(int)] *= .05
        mass.append(weights)
    z, post = np.stack(offsets, 1), np.stack(mass, 1)
    result = np.zeros((len(phi), 2))
    for a, b in [(-1, 1), (1, -1), (1, 1), (-1, -1)]:
        config = np.array([a, b, -a, -b])
        use = (sign == config).all(1)
        if not use.any():
            continue
        for cols in ([slice(0, 4, 2), slice(1, 4, 2)] if name == 'Solo' else [slice(None)]):
            for candidate in [1, -1]:
                wrong = config[cols] != candidate
                result[use] += candidate*evidence(z[use, :, cols], covars(p, name, wrong), post[use])
    return result


def check_readout(raw, out, k, block, spec, photo, stats):
    entry, planes = photo
    links = sources(block, raw, risk.CASE, review.SCHEDULES[k])[0]
    gate = out['layer'][:, k] == 2
    pick = np.flatnonzero(gate)
    speed = out['state'][I, R, 2]
    spin = np.sign(speed)
    assert (spin != 0).all()
    ids = out['lookup'][k]
    start = axis(out['prefix'][I, R, 4])
    end = axis(out['tail'][ids[:, -1]])
    eyes = axis(out['each'][ids[:, :3]])
    mask = out['mask'][:, k]
    v = out['extra'][:, k, 2]
    pred = np.tile(v[:, None, None], (1, 9, 2))
    pred[:, 0] = check_template(out, k, start, end, eyes, spin)[:, None]
    delta = np.zeros((len(ROW), 8, 2))
    if len(pick):
        origin = planes[links[pick, 3], [0, 1]] if k else entry[I[pick], R[pick]]
        active = [2*k, 1]
        actual = planes[links[pick][:, active], [0, 1]]
        stamp = review.SCHEDULES[k][5:][active]
        polar = raw['polarity'][I[pick]][:, stamp]
        x = eyes[pick][:, active]/(end if k else start)[pick, None, None]
        sign = np.sign(np.angle(x**2))*spin[pick, None, None]*(1-2*k)
        same(sign[:, 0], -sign[:, 1])
        assert np.abs(sign).min() == 1.
        parity = (start[pick]/end[pick]).real < 0.
        for index, name in enumerate(NAMES[1:]):
            d = evaluate(name, spec, spin[pick], sign, k, origin, actual, polar, out['address'][pick, k])
            delta[pick, index] = d
            preferred = (d > 0) != parity[:, None]
            value = np.where(abs(d) > 1.e-8, preferred, v[pick, None])
            pred[pick, index+1] = np.where(mask[pick, None] == 3, value, mask[pick, None]-1)
    gap(delta, out['ratio'][:, k], stats, 'log_ratio', 1.e-7)
    same(pred, out['joint'][:, k])
    same(pred[:, -2, 0], pred[:, -2, 1])
    assert (mask[:, None, None] & (1 << pred)).all()
    stats['joint_answers'] += pred.size
    stats['conflict_packets'] += len(pick)
    stats['conflict_ratios'] += len(pick)*16
    return pred


def costs(raw, out, block, truth, clocks, spec, photo, data, stats):
    reduced = []
    for k in [0, 1]:
        extra = check_readout(raw, out, k, block, spec, photo, stats)
        bit = ((M != 0) & (raw['flip'][I] == out['address'][:, k]+1)).astype(int)
        def mistakes(b):
            value = np.column_stack([out['policies'][ROW, k, :, b], out['extra'][:, k],
                                     out['added'][:, k], extra[ROW, :, b]])
            return (value != truth[:, None]).astype('i4')
        accurate, reversed_bit = mistakes(bit), mistakes(1-bit)
        loss = 19*accurate+reversed_bit
        gate = out['layer'][:, k] == 2
        delta = loss[:, 10:11]-loss
        reduced.append(dict(loss=loss, inside=loss*gate[:, None], gate=gate,
                            perfect=accurate, inverted=reversed_bit,
                            saved=np.maximum(delta, 0), lost=np.maximum(-delta, 0),
                            response=accurate != reversed_bit))
    for j, clock in enumerate(clocks.T):
        for metric in reduced[0]:
            chosen = reduced[0][metric].copy()
            take = clock.astype(bool)
            chosen[take] = reduced[1][metric][take]
            same(grouped(chosen), data[metric][:, :, :, j])
