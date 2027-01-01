"""Independent physical and photometric reconstruction for B45.19d.

Uses complex image moments, an independent integrator, augmented least squares,
and only the historical fit bank when reproducing the optical fit.
"""
import json
import numpy as np
import b4518_optics as optics
import b4518d_audit as review
import b4519b_check as role
from b4518_core import ROOT, require, same, scene

HERE = ROOT/'joint'
RATE = np.pi/(2*.932)
LAG = .021*RATE*(3/16)


def phases(t, law, short, u, v):
    rise = role.rise
    if law.startswith('F'):
        x, pause = t, .54
        p = .54*v
        q = (.983*v-.368*p)/.615
        assert ((t <= 1.38) | (t >= 1.39)).all()
        common = np.where(t <= 1.38, p*rise(t-1.012), .983*v-q*(2-t))
    else:
        x, pause = t-1, .46
        p = .05+1.4*u
        q = (.983*u-.423*p)/.543
        assert ((t <= .435) | (t >= .445)).all()
        common = np.where(t <= .435, p*rise(t-.012), .983*u-q*rise(.988-t))
    gap = .016 if short else 0.
    stop = pause+gap/2
    resume = pause-gap/2
    first = np.where(x <= pause/2, rise(x-.012), stop-.034-rise(stop-x-.012))
    second = np.where(x <= (1+pause)/2, rise(x-resume-.012), 1-resume-.034-rise(1-x-.012))
    rate = np.pi/(2*(.932+gap))
    assert .012-gap/2 > 0 and 0 < min(p, q) <= max(p, q) < RATE and 0 < rate <= RATE
    return common, (first+second)*rate


def trajectory(raw, i, law):
    """Rebuild both clean worlds and the two perturbed banks in complex form."""
    r, angle, sign, first, u, v, mx, my, dx, dy = raw['parameters'][i]
    rate = np.pi/1.864
    assert 2*r >= .14 and rate*r+abs(dx+1j*dy) <= .16
    assert u*(1+.017*1.5/.16) < rate and 6*.017*u/.16**2 < 100*rate
    optics.close([r*rate+abs(dx+1j*dy), 2*r, r*np.hypot(100*rate, rate**2),
                  rate, 100*rate], raw['envelope'][i], 1.e-12)
    t = optics.TIME[:, None]+raw['width'][i, :, None]*optics.TICKS
    tau = np.clip((-.04-t)/.16, 0., 1.)
    prev = -u*(role.rise(-.012-t)+.017*tau**2*(3-2*tau))
    advance, split = phases(t, law, raw['short'][i], u, v)
    optics.close(split[-1], np.pi/2)
    center = mx+1j*my+t*(dx+1j*dy)
    direction = np.array([first, -first])[:, None, None]
    pointer = r*np.exp(1j*(angle+sign*(prev+advance+direction*split)))
    observed = raw['actual'][i]
    optics.close(observed[..., 0]+1j*observed[..., 1],
                 np.stack([center+pointer, center-pointer], -1)[:, :, 4])
    rng = np.random.default_rng([451907, int(raw['seed'][i])])
    offsets = rng.choice([-1., 1.], 8)*rng.uniform(.008, .105, 8)
    if 'C' in law:
        offsets[4:] = offsets[:4]
    same(offsets.reshape(2, 4), raw['offset'][i])
    branches = [pointer]
    for delta in np.split(offsets, 2):
        altered = pointer.copy()
        for j, value in zip([5, 6, 8, 9], delta, strict=True):
            altered[:, j] *= np.exp(1j*value)
        branches.append(altered)
    z = np.concatenate(branches)
    moved = center+(raw['jitter'][i, :, 0]+1j*raw['jitter'][i, :, 1])[:, None]
    return np.stack([moved+z, moved-z], -1)


def mod(x):
    return .5*np.angle(np.exp(2j*x))


def extract(index, pixels, rows, hom):
    n = len(hom)
    use = pixels > 7
    j = rows[use]
    value = pixels[use]-7.
    row, col = np.divmod(index[use], 160)
    uv = np.stack([col, row, np.ones(len(row))], 1)
    inv = np.linalg.solve(hom, np.broadcast_to(np.eye(3), hom.shape))
    x, y, d = np.einsum('ijk,ik->ij', inv[j], uv).T
    z = (x+1j*y)/d
    # |det(inv)| is constant across one frame, so it drops out.
    area = abs(d)**-3
    w = area*value
    def reduce(a):
        return np.bincount(j, a, minlength=n)
    def mix(a):
        return reduce(a.real)+1j*reduce(a.imag)
    delta = z-(mix(w*z)/reduce(w))[j]
    main = np.exp(-.5j*np.angle(mix(w*delta**2)))
    group = j+n*((main[j]*delta).real > 0)
    t = value/np.maximum(1., reduce(w*value)/reduce(w))[j]

    def pair(a):
        return np.bincount(group, a, minlength=2*n).reshape(2, n)
    def estimate(level):
        w = level*area
        midpoint = (pair(w*z.real)+1j*pair(w*z.imag))/pair(w)
        return np.angle(midpoint[1]-midpoint[0])
    modes = [t, t**.5, t**2, (t-.15).clip(min=0), np.minimum(t, .8), t > .55,
             np.minimum(.60, np.maximum(0, t-.15))/.60,
             np.minimum(.55, np.maximum(0, t-.45))/.55]
    theta = np.stack([estimate(x) for x in modes], 1)
    return np.c_[theta[:, 0], mod(theta[:, 1:]-theta[:, 0:1])]


def reference(raw):
    im = raw['entry'].reshape(-1, 19200)
    row, col = np.nonzero(im)
    hom = np.repeat(raw['hom'], 2, axis=0).reshape(-1, 3, 3)
    return extract(col, im[row, col], row, hom).reshape(40, 2, 2, 8)


def bank(raw, selection=None):
    group = np.repeat(np.arange(40), raw['length'])
    rows = np.repeat(np.arange(len(group)*2), raw['counts'].ravel())
    result = np.full((len(group), 2, 8), np.nan)
    if selection is None:
        chosen = np.arange(len(group))
    else:
        chosen = np.unique(selection)
    for a in range(0, len(chosen), 280):
        src = chosen[a:a+280]
        loc = np.full(len(group), -1, dtype=int)
        loc[src] = np.arange(len(src))
        chosen_rows = loc[rows//2] >= 0
        dest = 2*loc[rows[chosen_rows]//2]+rows[chosen_rows]%2
        h = raw['hom'][group[src]].reshape(-1, 3, 3)
        values = extract(raw['index'][chosen_rows], raw['pixels'][chosen_rows], dest, h)
        result[src] = values.reshape(-1, 2, 8)
    return result


def remeasure(raw, stats):
    start, planes = reference(raw), bank(raw)
    for a, key in [(start, 'entrance'), (planes, 'planes')]:
        residual = mod(a-raw[key])
        review.gap(residual, 0., stats, 'angles', 1.e-11)
        stats['angle_values'] += a.size
    return start, planes


def historical(spec):
    if require('train') != spec['train'] or not __debug__:
        raise ValueError('Historical inputs or assertions missing')
    arrays = [[], []]
    rotations = []
    for law in ('D', 'F', 'DT', 'FT'):
        early = law[0] == 'F'
        ticks = (4, 5) if early else (10, 9)
        for j in range(12):
            raw = scene('fit', law, j)
            sources = raw['link'][:, :, :, :2]
            plane = bank(raw, sources[..., [k-5 for k in ticks if k >= 5]])
            entry = reference(raw) if early else plane[sources[:, :, 0, 0, 5]]
            for mode, k in enumerate(ticks):
                for r in (0, 1):
                    extra = raw['beta']*r/2.
                    if not mode:
                        rotations.extend(extra)
                    for world in range(1+mode):
                        theta = np.angle(review.axis(raw['actual'][:, world, k]))
                        targets = theta[:, None]+np.stack([extra, -extra], 1)
                        for inverted in range(1+mode):
                            if mode:
                                measured = plane[sources[:, r, inverted, world, k-5]]
                                spin = raw['parameters'][:, 2:4].prod(1)*(-1)**(inverted+world)
                                lag = (LAG*spin*raw['polarity'][:, k])[:, None]*np.array([1., -1.])
                                x = np.concatenate([measured[..., 1:], lag[..., None]], 2)
                            else:
                                measured, x = entry[:, r], entry[:, r, :, 1:]
                            arrays[mode].append((x, mod(targets-measured[..., 0])))
    peak = 0.
    for name in ['Joint', 'Cap']:
        values = spec[name]
        for moving, key in enumerate(['still', 'moving']):
            x, y = (np.concatenate(v) for v in zip(*arrays[moving], strict=True))
            assert y.size == spec[key]
            z = x.reshape(y.size, 7+moving)
            if name == 'Joint':
                penalized = np.vstack([z, np.sqrt(len(z)*1.e-6)*np.eye(7+moving)])
                w = np.linalg.lstsq(penalized, np.r_[y.ravel(), np.zeros(7+moving)], rcond=None)[0]
            else:
                w = np.eye(7)[3]
                if moving:
                    w = np.append(w, -1.)
            peak = max(peak, float(abs(w-values[key]).max()))
            err = (y.ravel()-z@w).reshape(-1, 2)
            def moment(x):
                return max(1.e-6, np.square(x).mean())
            if moving:
                optics.close(moment(err), values['view'])
            else:
                optics.close(moment(err), values['solo'])
                optics.close(moment(err.mean(1)), values['reference'])
        optics.close(np.square(rotations).mean(), values['tilt'])
    assert peak < 1.e-10
    return peak


if __name__ == '__main__':
    print('JOINT_FIT_DIFFERENCE', historical(json.loads((HERE/'weights.json').read_bytes())))
