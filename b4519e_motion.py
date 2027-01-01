"""B45.19e synthetic motion interventions. The timing layer never imports this file."""
from unittest.mock import patch
import numpy as np
from b4514_bank import unit
from b4514_grid import TAPS
from b4518_core import TIMES, TRIGGERS
import b4518_camera as camera
from b4519_motion import primitive
from b4519b_motion import SOURCE

RATE = np.pi/1.864
FIT = 'FRS'
LAWS = [kind+str(bit) for kind in 'FDNK' for bit in range(2)]


def motion(t, kind, short, u, v, seed):
    if kind not in 'FRSDNK' or len(kind) != 1 or short not in (0, 1):
        raise ValueError('Invalid intervention')
    cut = .016*int(short)
    omega = np.pi/(2*(.932+cut))
    if kind == 'F':
        p = r = .54*v
        q = (.983*v-.368*p)/.615
        same = p*primitive(t-1.012)+(q-p)*primitive(t-1.380)
        start, pause = 0., .54
    else:
        if kind in 'RS':
            tag = int(kind == 'S')
            low = (0.72, 1.39)[tag]
            x = np.random.default_rng([451909, int(seed)]).random(2)[tag]
            p = low+(RATE-low)*x
        elif kind == 'K':
            p = omega
        elif kind == 'N':
            z = 2*np.pi*(u-.8)/.3
            p = 1.52+.12*np.sin(z)
        else:
            p = .05+1.4*u
        r = 1.39-.15*np.cos(z) if kind == 'N' else p
        q = (.983*u-.278*p-.145*r)/.543
        same = (p*primitive(t-.012)+(r-p)*primitive(t-.290)
                +(q-r)*primitive(t-.435)-q*primitive(t-.978))
        same = np.where(t >= .988, .983*u, same)
        start, pause = 1., .46
    assert 0 < min(p, q, r) <= max(p, q, r) <= RATE
    x = t-start
    phase = (primitive(x-.012)-primitive(x-pause+.022-cut/2)
             +primitive(x-pause-.012+cut/2)-primitive(x-.978))
    return same, phase*omega


def geometry(seed, label, hom, kind, short, common):
    data, _ = SOURCE(seed, label, hom)
    r, phi, sign, first, u, v, mx, my, dx, dy = data['parameters']
    t = TIMES[5:, None]+data['width'][5:, None]*TAPS/8
    shared, split = motion(t, kind, short, u, v, seed)
    np.testing.assert_allclose(split[-1], np.pi/2, rtol=0., atol=3.e-15)
    actual = phi+sign*(shared+np.array([first, -first])[:, None, None]*split)
    rng = np.random.default_rng([451908, int(seed)])
    change = rng.choice([-1., 1.], (2, 4))*rng.uniform(.008, .105, (2, 4))
    if common:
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
    lookup = {i:(a, b) for i, a, b in zip(sub['seed'], sub['short'], sub['common'], strict=True)}
    def changed(seed, label, hom):
        return geometry(seed, label, hom, law[0], *lookup[seed])
    assert np.unique(sub['degraded']).size == 1
    with patch.object(camera, 'geometry', changed):
        return camera.render(sub, 'FT' if sub['degraded'][0] else 'F', grid)
