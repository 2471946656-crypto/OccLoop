"""Fresh paired motion curves and same-window independent / common deflections."""
from unittest.mock import patch
import numpy as np

from b4514_bank import unit
from b4514_grid import TAPS
from b4518_core import TIMES, TRIGGERS
import b4518_camera as camera
from b4519_motion import primitive
from b4519b_motion import SOURCE

LAWS = ('F', 'D', 'FT', 'DT', 'FC', 'DC', 'FCT', 'DCT')


def motion(t, law, short, u, v):
    if law not in LAWS or not np.isin(short, [0, 1]):
        raise ValueError('Invalid intervention')
    cut = .016*int(short)
    if law[0] == 'F':
        p = .54*v
        q = (.983*v-.368*p)/.615
        same = p*primitive(t-1.012)+(q-p)*primitive(t-1.380)
        start, pause = 0., .54
    else:
        p = 1.38+1.4*(u-.95)
        q = (.983*u-.423*p)/.543
        same = p*primitive(t-.012)+(q-p)*primitive(t-.435)-q*primitive(t-.978)
        same = np.where(t >= .988, .983*u, same)
        start, pause = 1., .46
    assert 0 < min(p, q) <= max(p, q) < np.pi/1.864
    x = t-start
    phase = (primitive(x-.012)-primitive(x-pause+.022-cut/2)
             +primitive(x-pause-.012+cut/2)-primitive(x-.978))
    return same, phase*(np.pi/(2*(.932+cut)))


def geometry(seed, label, hom, law, short):
    data, _ = SOURCE(seed, label, hom)
    r, phi, sign, first, u, v, mx, my, dx, dy = data['parameters']
    t = TIMES[5:, None]+data['width'][5:, None]*TAPS/8
    shared, split = motion(t, law, short, u, v)
    np.testing.assert_allclose(split[-1], np.pi/2, rtol=0., atol=3.e-15)
    actual = phi+sign*(shared+np.array([first, -first])[:, None, None]*split)
    rng = np.random.default_rng([451907, int(seed)])
    change = rng.choice([-1., 1.], (2, 4))*rng.uniform(.008, .105, (2, 4))
    if 'C' in law:
        change[1] = change[0]
    rotation = np.zeros((3, 6))
    rotation[1:, TRIGGERS] = change
    angle = (actual[None]+rotation[:, None, :, None]).reshape(6, 6, 9)
    mid = np.array([mx, my])+t[..., None]*np.array([dx, dy])
    ray = r*unit(angle)
    poses = mid[None, :, :, None, :]+np.stack([ray, -ray], -2)
    data['actual'][:, 5:] = poses[:2, :, 4]
    data['offset'] = change
    del data['legacy']
    return data, poses+data['jitter'][None, 5:, None, None, :]


def render(sub, law, grid):
    lookup = dict(zip(sub['seed'], sub['short'], strict=True))
    def changed(seed, label, hom):
        return geometry(seed, label, hom, law, lookup[seed])
    with patch.object(camera, 'geometry', changed):
        return camera.render(sub, 'FT' if law.endswith('T') else 'F', grid)
