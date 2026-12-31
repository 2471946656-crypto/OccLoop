"""B45.18b. Camera-specific false associations with synchronized shutters.

Only this assembly layer can select a source from the image bank. Readout
receives measurements from one paid packet, never source or event indices.
"""
import numpy as np
import b4518_schedule as timing
from b4518_core import ROOT, SLOTS, BRIDGE, TRIGGERS, same
from b45.timing import stable

HERE = ROOT/'dual'
SHAPE = (40, 2, 2, 2, 4, 4, 2)  # group, rig, inversion, foil, left, right, identity
MENU = SLOTS[BRIDGE]
CLOCKS = ['014', '034', 'U', 'Phase', 'C', 'V']
READERS = ['G', 'B', 'H', 'K', 'J', 'T', 'T2', 'E']


def recipes(raw, slots, case):
    """One immutable fault window per camera, including when it is skipped."""
    i, rig, mode, arm, left, right, world = case
    event = TRIGGERS[np.column_stack([left, right])]
    post = slots[5:]-5
    flip = ((mode[:, None] == 1) & (raw['flip'][i, None] == np.arange(1, 5)))
    src = np.where(event[:, None, :] == post[None, :, None],
                   2+arm[:, None, None], world[:, None, None])
    return raw['link'][i[:, None, None], rig[:, None, None],
                       flip[:, :, None].astype(int), src, post[None, :, None]]


def gather(raw, rows, length, hom):
    """Replicate or join sparse camera planes, preserving the pixel order."""
    lens = raw['counts'].ravel().astype('i8')
    picked = rows.ravel()
    size = lens[picked]
    dest = np.cumsum(size)-size
    start = (np.cumsum(lens)-lens)[picked]
    index = np.repeat(start-dest, size)+np.arange(size.sum())
    return timing.tail_measure(size.reshape(-1, 2), raw['index'][index],
                               raw['pixels'][index], length, hom)


def mixed(raw, paths):
    """A pair id in each column supplies *only* that camera's bytes."""
    unique, inv = np.unique(paths.reshape(-1, 2), axis=0, return_inverse=True)
    lookup = inv.reshape(paths.shape[:-1])
    same(unique[lookup], paths)
    group = np.repeat(np.arange(len(raw['length'])), raw['length'])
    owners = group[unique]
    same(owners[:, 0], owners[:, 1])
    assert (np.diff(owners[:, 0]) >= 0).all()
    length = np.bincount(owners[:, 0], minlength=len(raw['length']))
    assert (length > 0).all()
    pairs = 2*unique+np.arange(2)
    stereo = gather(raw, pairs, length, raw['hom'])
    per_eye = []
    for cam in (0, 1):
        # Duplicating one view with its own homography returns the single
        # camera centre before fusion, with consistent internal x ordering.
        rows, restore = np.unique(pairs[:, cam], return_inverse=True)
        counts = np.bincount(group[rows//2], minlength=len(length))
        maps = raw['hom'][:, [cam, cam]]
        values = gather(raw, np.repeat(rows[:, None], 2, 1), counts, maps)
        per_eye.append(values['center'][restore])
    each = np.stack(per_eye, axis=1)
    assert np.isfinite(each).all() and np.isfinite(stereo['center']).all()
    return lookup, unique, stereo, each


def prepare(raw, meter, api):
    """Offline optical cache. Its indices stay on the simulator side."""
    case = np.indices(SHAPE, dtype='i4').reshape(7, -1)
    paths = np.stack([recipes(raw, slots, case) for slots in MENU])
    same(paths[0, :, 0], paths[1, :, 0])
    same(paths[0, :, -1], paths[1, :, -1])
    lookup, key, stereo, each = mixed(raw, paths)
    result = []
    for r in (0, 1):
        frames = np.concatenate([raw['white'], raw['entry'][:, r:r+1]], 1)
        result.append(timing.history(frames, raw['hom'], raw['width'][:, :5],
                                     raw['polarity'][:, :5], meter, api))
    state = np.stack([v[0] for v in result], 1)
    prefix = {k:np.stack([v[1][k] for v in result], 1) for k in result[0][1]}
    return case, lookup, key, state, prefix, stereo, each


def choose(state, entry, sixth, net):
    """Use no later image to choose the seventh pair."""
    x = timing.clock_features(state, entry, sixth)
    legacy = timing.clocks(x, net)[0] == BRIDGE[1]
    deviation = stable.residual(state, entry, sixth)
    adaptive = stable.decide(state, deviation)[0]
    simple = (state[:, 0] >= 0.) & (deviation <= .05+stable.RADIUS)
    return np.column_stack([np.zeros(len(x)), np.ones(len(x)), adaptive,
                            legacy[:, 5], legacy[:, 6], simple]).astype('i1')


def tracks(mid, single):
    """Same five-pair prefix and exit, camera-specific internal centres."""
    assert mid.shape == (len(mid), 9, 2, 2)
    assert single.shape == (len(mid), 3, 2, 2, 2)
    centers = np.repeat(mid[:, None], 2, 1)
    centers[:, :, 5:8] = single.swapaxes(1, 2)
    return centers


def contrast(single):
    """Unordered centres, no matching between cameras. Three values per take."""
    vec = single[..., 1, :]-single[..., 0, :]
    a, b = vec[:, :, 0], vec[:, :, 1]
    area = a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
    return area**2/((a*a).sum(-1)*(b*b).sum(-1))
