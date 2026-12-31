"""Physical B45.19a shift with calibrated stereo exposures and a fixed acquisition menu."""
from unittest.mock import patch
import numpy as np

from b4514_bank import unit
from b4514_grid import TAPS
from b4518_core import TIMES, TRIGGERS
import b4518_camera as camera

SOURCE = camera.geometry
SPEED = np.pi/1.864
LAWS = ('F', 'D', 'C', 'FT', 'DT', 'CT')


def primitive(t):
    return np.clip(t, 0., .01)**2/.02+np.maximum(0., t-.01)


def segment(t, a, b):
    return primitive(t-a-.012)-primitive(t-b+.022)


def angles(t, law, u, v):
    """Continuous orientation from t=0 onward. All laws share the W history."""
    if law not in LAWS or np.min(t) < 0.:
        raise ValueError('Unknown law or negative time')
    if law.startswith('F'):
        common = v*primitive(t-1.012)
        phase = SPEED*(segment(t, 0., .625)+segment(t, .625, 1.))
    else:
        speed = SPEED if law.startswith('C') else 1.25
        last = (.983*u-.388*speed)/.578
        assert 0. < last < SPEED
        common = speed*primitive(t-.012)+(last-speed)*primitive(t-.400)-last*primitive(t-.978)
        phase = SPEED*(segment(t, 1., 1.375)+segment(t, 1.375, 2.))
    return common, phase


def geometry(seed, law, base, kind):
    # The upstream F prefix has the W motion at all five historical exposures.
    assert law == 'F'+kind[1:]
    data, _ = SOURCE(seed, law, base)
    r, phi, sign, first, u, v, mx, my, dx, dy = data['parameters']
    time = TIMES[5:, None]+data['width'][5:, None]*TAPS/8
    shared, split = angles(time, kind, u, v)
    np.testing.assert_allclose(split[-1], np.pi/2, atol=2.e-15, rtol=0.)
    heading = phi+sign*(shared+np.array([first, -first])[:, None, None]*split)
    rng = np.random.default_rng([451904, int(seed)])
    eps = rng.choice([-1., 1.], 4)*rng.uniform(.03, .07, 4)
    change = np.zeros(6)
    change[TRIGGERS] = eps
    # Slots 0/1 are the physical worlds, 2/3 their offset counterparts.
    # 4/5 repeat the physical worlds to preserve the optical bank's shape.
    all_angles = np.concatenate([heading, heading+change[None, :, None], heading])
    center = np.array([mx, my])+time[..., None]*np.array([dx, dy])
    offset = r*unit(all_angles)
    bodies = center[None, :, :, None, :]+np.stack([offset, -offset], axis=-2)
    data['actual'][:, 5:] = bodies[:2, :, 4]
    data['offset'] = eps
    del data['legacy']
    # Camera metadata, including the unused legacy noise draw, remains checkable.
    return data, bodies+data['jitter'][None, 5:, None, None, :]


def render(sub, kind, grid):
    if kind not in LAWS:
        raise ValueError('Unknown law')
    def new(seed, name, hom):
        return geometry(seed, name, hom, kind)
    with patch.object(camera, 'geometry', new):
        return camera.render(sub, 'F'+kind[1:], grid)


def assign(raw, slots, case):
    i, rig, mode, mechanism, l, r, w = case
    ticks = slots[5:]-5
    replace = ticks[None, :, None] == TRIGGERS[np.column_stack([l, r])][:, None, :]
    alternative = 1-w+2*mechanism
    bank = np.where(replace, alternative[:, None, None], w[:, None, None])
    order = (mode[:, None] == 1) & (raw['flip'][i, None] == np.arange(1, 5))
    return raw['link'][i[:, None, None], rig[:, None, None], order[:, :, None].astype(int),
                       bank, ticks[None, :, None]]
