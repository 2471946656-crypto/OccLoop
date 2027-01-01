"""New piecewise speeds for B45.19b. Rendering only, no decisions."""
from unittest.mock import patch
import numpy as np
from b4514_bank import unit
from b4514_grid import TAPS
from b4518_core import TIMES, TRIGGERS
import b4518_camera as camera
from b4519_motion import SPEED, primitive, segment

LAWS = ('F', 'L', 'R', 'FT', 'LT', 'RT')
SOURCE = camera.geometry


def motion(t, kind, u, v):
    if kind not in LAWS or np.min(t) < 0.:
        raise ValueError('Unsupported motion or time')
    if kind[0] == 'F':
        p = .30*v
        q = (.983*v-.388*p)/.595
        shift = p*primitive(t-1.012)+(q-p)*primitive(t-1.4)
        start = 0.
    else:
        p = .8+.12*(u-.95) if kind[0] == 'L' else 1.6+.15*(u-.95)
        q = (.983*u-.455*p)/.511
        shift = p*primitive(t-.012)+(q-p)*primitive(t-.467)-q*primitive(t-.978)
        shift = np.where(t >= .988, .983*u, shift)
        start = 1.
    assert 0 < min(p, q) <= max(p, q) < SPEED
    split = SPEED*(segment(t, start, start+.5)+segment(t, start+.5, start+1))
    return shift, split


def geometry(seed, law, base, kind):
    assert law == 'F'+kind[1:]
    data, _ = SOURCE(seed, law, base)
    r, phi, sign, first, u, v, mx, my, dx, dy = data['parameters']
    time = TIMES[5:, None]+data['width'][5:, None]*TAPS/8
    shared, split = motion(time, kind, u, v)
    np.testing.assert_allclose(split[-1], np.pi/2, rtol=0., atol=3.e-15)
    heading = phi+sign*(shared+np.array([first, -first])[:, None, None]*split)
    rng = np.random.default_rng([451905, int(seed)])
    eps = rng.choice([-1., 1.], 4)*rng.uniform(.018, .092, 4)
    change = np.zeros(6)
    change[TRIGGERS] = eps
    angles = np.concatenate([heading, heading+change[None, :, None], heading])
    center = np.array([mx, my])+time[..., None]*np.array([dx, dy])
    offset = r*unit(angles)
    bodies = center[None, :, :, None, :]+np.stack([offset, -offset], axis=-2)
    data['actual'][:, 5:] = bodies[:2, :, 4]
    data['offset'] = eps
    del data['legacy']
    return data, bodies+data['jitter'][None, 5:, None, None, :]


def render(sub, kind, grid):
    if kind not in LAWS:
        raise ValueError('Wrong speed curve')
    def new(seed, name, hom):
        return geometry(seed, name, hom, kind)
    with patch.object(camera, 'geometry', new):
        return camera.render(sub, 'F'+kind[1:], grid)
