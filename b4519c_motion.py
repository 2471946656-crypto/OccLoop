"""Simulate a rotated same-world or opposite-world association independently per camera."""
from unittest.mock import patch
import numpy as np

from b4514_bank import unit
from b4514_grid import TAPS
from b4518_core import TIMES, TRIGGERS
import b4518_camera as camera
from b4519b_motion import LAWS, SOURCE, motion

ARMS = (('OO', 'PP'), ('OP', 'PO'))  # block number, then the inherited binary case axis


def geometry(seed, label, hom, law):
    if law not in LAWS or label != 'F'+law[1:]:
        raise ValueError('Unsupported speed law')
    data, _ = SOURCE(seed, label, hom)
    r, phi, sign, first, u, v, mx, my, dx, dy = data['parameters']
    t = TIMES[5:, None]+data['width'][5:, None]*TAPS/8
    common, split = motion(t, law, u, v)
    actual = phi+sign*(common+np.array([first, -first])[:, None, None]*split)
    rng = np.random.default_rng([451906, int(seed)])
    change = rng.choice([-1., 1.], (2, 4))*rng.uniform(.008, .105, (2, 4))
    # Slots 0:2 clean, 2:4 perturbed for left, 4:6 perturbed for right.
    rotation = np.zeros((3, 6))
    rotation[1:, TRIGGERS] = change
    angle = (actual[None]+rotation[:, None, :, None]).reshape(6, 6, 9)
    mid = np.array([mx, my])+t[..., None]*np.array([dx, dy])
    axis = r*unit(angle)
    poses = mid[None, :, :, None, :]+np.stack([axis, -axis], -2)
    data['actual'][:, 5:] = poses[:2, :, 4]
    data['offset'] = change
    del data['legacy']
    return data, poses+data['jitter'][None, 5:, None, None, :]


def render(sub, law, grid):
    def changed(seed, label, hom):
        return geometry(seed, label, hom, law)
    with patch.object(camera, 'geometry', changed):
        return camera.render(sub, 'F'+law[1:], grid)


def assign(block, raw, slots, case):
    """Index each eye independently. Both schedules share the latent fault times."""
    if block not in (0, 1):
        raise ValueError('Unknown pair of mechanisms')
    i, rig, mode, arm, left, right, w = case
    ticks = slots[5:]-5
    replaced = TRIGGERS[np.column_stack([left, right])][:, None, :] == ticks[None, :, None]
    opposite = (arm[:, None] ^ np.array([0, block])) == 0
    corrupt = np.array([2, 4])+(w[:, None] ^ opposite)
    bank = np.where(replaced, corrupt[:, None], w[:, None, None])
    order = (mode[:, None] == 1) & (raw['flip'][i, None] == np.arange(1, 5))
    return raw['link'][i[:, None, None], rig[:, None, None], order[:, :, None].astype(int),
                       bank, ticks[None, :, None]]
