"""Independent B45.18 pixel audit. No B45.18 camera or inference imports.

Complex trajectories, interval-integrated rays, and separate sums over the nine
shutter weights. All entries, including counterfactual and unselected ones.
"""
from collections import Counter
import argparse
import numpy as np
from b4514_sensor_check import POINTS, GRID
from b4515k_verify import maps
import b4515m_sensorcheck as sensor
import b4517_audit as edge
from b4518_core import ROOT, LAWS, check, require, dump, parts, scene, same

TIME = np.array([-1, -.75, -.5, -.25, 0, .375, .75, 1, 1.25, 1.625, 2])
TICKS = np.linspace(-.5, .5, 9)


def close(a, b, atol=1.e-13):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0.)


def poses(raw, i, law):
    """Solve both histories and both foil types independently of the renderer."""
    r, angle, sign, first, u, v, mx, my, dx, dy = raw['parameters'][i]
    rate = np.pi/1.864
    assert sign in (-1, 1) and first in (-1, 1)
    assert 2*r >= .14 and rate*r+abs(dx+1j*dy) <= .16 and rate < 1.70
    assert u*(1+.017*1.5/.16) < rate and 6*.017*u/.16**2 < 100*rate
    close([r*rate+abs(dx+1j*dy), 2*r, r*np.hypot(100*rate, rate**2),
           rate, rate*100], raw['envelope'][i], 1.e-12)
    t = TIME[:, None]+raw['width'][i, :, None]*TICKS
    def rise(z):
        return np.where(z < 0, 0., np.where(z < .010, 50*z**2, z-.005))

    def pulse(a, b):
        return np.where(t <= (a+b)/2, rise(t-a-.012), b-a-.034-rise(b-t-.012))

    tau = np.clip((-.04-t)/.16, 0., 1.)
    early = -u*(rise(-.012-t)+.017*tau*tau*(3-2*tau))+v*rise(t-1.012)
    late = u*(.983-rise(.988-t))+v*rise(t-2.012)
    opening = law[0] == 'F'
    common = early if opening else late
    peak = rate*((pulse(0, .75)+pulse(.75, 1)) if opening
                 else (pulse(1, 1.25)+pulse(1.25, 2)))
    close(peak[-1], np.pi/2)
    turn = np.array([first, -first])[:, None, None]
    phase = common+turn*peak
    origin = mx+1j*my+t*(dx+1j*dy)
    arrow = r*np.exp(1j*(angle+sign*phase))
    real = np.stack([origin+arrow, origin-arrow], axis=-1)
    recorded = raw['actual'][i]
    close(recorded[..., 0]+1j*recorded[..., 1], real[:, :, 4])
    shifted = origin+(raw['jitter'][i, :, 0]+1j*raw['jitter'][i, :, 1])[:, None]
    alternative = np.concatenate([arrow, arrow[[0, 0]], arrow])
    h = 6 if opening else 8
    assert raw['legacy'][i] == h-5
    close(peak[h], np.full(9, peak[h, 4]))
    alternative[4:, h] = r*np.exp(1j*(angle+sign*(common[h]+int(not opening))))
    for j, (a, b) in zip((5, 6, 8, 9), raw['ghosts'][i], strict=True):
        alternative[2, j] = r*np.exp(1j*(angle+a+b*raw['width'][i, j]*TICKS))
        theta = late[j] if j < 7 else early[j]+np.pi/2
        alternative[3, j] = r*np.exp(1j*(angle+sign*theta))
    return np.stack([shifted+alternative, shifted-alternative], axis=-1)


def conditions(raw, g, i):
    seed = int(raw['seed'][i])
    def rng(k):
        return np.random.default_rng([k, seed])
    a = np.random.default_rng(seed+1000000)
    a.random(3)
    for cam, factor in enumerate([-1, 1]):
        rot = np.exp(1j*factor*a.uniform(.12, .36))
        x, y = a.uniform(-.04, .04, 2)
        zoom = a.uniform(.88, 1.06)
        h = g['hom'][cam]@np.array([[rot.real, -rot.imag, x], [rot.imag, rot.real, y], [0, 0, 1]])
        h[:2] = zoom*h[:2]+(1-zoom)*np.array([[79.5], [59.5]])*h[2]
        close(h, raw['hom'][i, cam], 1.e-11)
    a = rng(451581)
    xyz = [a.uniform(.09, .093), a.uniform(-np.pi, np.pi), *a.choice([-1, 1], 2),
           a.uniform(.8, 1.1), a.uniform(.65, 1.05), *a.uniform(-.055, .055, 2)]
    drift = a.uniform(0, .002)*np.exp(1j*a.uniform(-np.pi, np.pi))
    close([*xyz, drift.real, drift.imag], raw['parameters'][i])
    a, b = rng(451405), rng(451805)
    same(raw['width'][i], np.r_[a.uniform(.020, .022, 9)[:5], np.full(6, .021)])
    def draw(rand, n):
        return rand.uniform(.003, .012, n)*np.exp(1j*rand.uniform(-np.pi, np.pi, n))
    jitter = np.r_[draw(a, 9)[:5], draw(b, 6)]
    close(np.stack([jitter.real, jitter.imag], axis=-1), raw['jitter'][i])
    same(np.r_[a.choice([-1, 1], 9)[:5], b.choice([-1, 1], 6)], raw['polarity'][i])
    f = rng(451806)
    same(np.column_stack([f.uniform(-np.pi/2, np.pi/2, 4), f.uniform(-1.4, 1.4, 4)]), raw['ghosts'][i])
    f = rng(451711)
    assert f.choice([-1., 1.])*f.uniform(.004, .008) == raw['beta'][i]
    f = rng(451633)
    same(f.choice([-1., 1.], 2)*f.uniform(.0015, .0035, 2), raw['slope'][i])
    close(sensor.parameters(seed), raw['radiometry'][i])
    assert rng(451803).integers(1, 5) == raw['flip'][i]


def darkroom(h, cam, z, raw, i, observed, degraded):
    inv = np.linalg.inv(h)
    x, y, w = inv@POINTS
    world = (x+1j*y)/w
    blur = (1.65 if degraded else 1.22)*np.sqrt(abs(np.linalg.det(inv)/w**3))
    for j in range(5, 11):
        images = observed[:, :, j-5, cam]
        # All actual tap centers bound support, including the random replacement.
        pad = .07+blur.max()/2+1.e-9
        box = z[:, j].ravel()
        use = ((world.real >= box.real.min()-pad) & (world.real <= box.real.max()+pad) &
               (world.imag >= box.imag.min()-pad) & (world.imag <= box.imag.max()+pad))
        assert not images[:, :, ~use].any()
        dist = abs(world[use]-z[:, j, :, :, None]).min(axis=2)
        c = np.clip(.5+(.07-dist)/blur[use], 0., 1.)
        if degraded:
            c = (3-2*c)*c**2
        a = np.round(c*65535).astype(np.int64)
        g = np.random.default_rng([451406, int(raw['seed'][i]), j, cam])
        gain = g.uniform(120, 218) if degraded else g.uniform(145, 202)
        u, v = GRID[:, use]
        gain *= 1+(.25 if degraded else .12)*np.cos(.42*u+.21*v+g.uniform(0, 2*np.pi))**5
        noise = g.normal(0, 7.5 if degraded else 4., 19200)[use]
        ramp = np.arange(4, -5, -1) if cam else np.arange(-4, 5)
        for order in range(2):
            weights = 40+9*ramp*raw['polarity'][i, j]*(1-2*order)
            flux = np.einsum('t,ntp->np', weights, a)/(65535*360.)
            out = np.where(flux > 0., np.rint(flux*gain+noise), 0.)
            same(out.clip(0, 255).astype('u1'), images[order][:, use])


def validate(raw, law, grid):
    counts = raw['counts'].reshape(-1)
    edges = np.r_[0, counts.cumsum(dtype='i8')]
    assert edges[-1] == len(raw['pixels']) and (raw['pixels'] > 0).all()
    degraded = law.endswith('T')
    first = 0
    shifted = maps(raw)
    for i, seed in enumerate(raw['seed']):
        conditions(raw, grid, i)
        z = poses(raw, i, law)
        n = int(raw['length'][i])
        cut = slice(edges[first*2], edges[(first+n)*2])
        index = raw['index'][cut]
        rows = np.repeat(np.arange(2*n), raw['counts'][first:first+n].ravel())
        assert (np.diff(19200*rows+index) > 0).all() and index.max() < 19200
        bank = np.zeros((2*n, 19200), 'u1')
        bank[rows, index] = raw['pixels'][cut]
        bank = bank.reshape(n, 2, 19200)
        link = raw['link'][i]-first
        same(np.unique(link), np.arange(n))
        assert len({image.tobytes() for image in bank}) == n
        first += n
        for cam in (0, 1):
            slope, radiometry = 1j*raw['slope'][i, cam], raw['radiometry'][i, cam]
            for k in range(4):
                image = edge.single(seed, z[:1, k], raw['hom'][i, cam], cam, 1., radiometry,
                                    degraded, slope, k)
                same(image[2, 0], raw['white'][i, k, cam].ravel())
            for rig, hom in enumerate((raw['hom'][i, cam], shifted[i, cam])):
                image = edge.single(seed, z[:1, 4], hom, cam, raw['polarity'][i, 4], radiometry,
                                    degraded, slope, 4)
                same(image[0, 0], raw['entry'][i, rig, cam].ravel())
                darkroom(hom, cam, z, raw, i, bank[link[rig]], degraded)
    assert first == len(raw['counts'])
    return dict(groups_by_law=len(raw['seed']), stored_tail_images=2*first,
                prefix_images=12*len(raw['seed']), expanded_tail_images=288*len(raw['seed']))


def main(split, lock, law, start, stop):
    grid = check()
    same(grid['times'], TIME)
    if split == 'test':
        assert lock == require('bound')
    results = Counter()
    for l, j in parts(split):
        if (law is not None and l != law) or j < start or (stop is not None and j >= stop):
            continue
        stats = validate(scene(split, l, j), l, grid)
        results.update(stats)
        print('OPTICS', split, l, j, stats['stored_tail_images'], flush=True)
    print('CHECKED', results, flush=True)
    if split == 'test' and law is None and start == 0 and stop is None:
        dump(ROOT/'optics.json', dict(manifest=lock, **results, exact=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', choices=['fit', 'dev', 'test'])
    p.add_argument('--law', choices=LAWS)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--stop', type=int)
    p.add_argument('--lock')
    args = p.parse_args()
    main(args.split, args.lock, args.law, args.start, args.stop)
