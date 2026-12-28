"""Independent reconstruction of B45.15a sensor outputs and complementary packets.

Use B45.14's audit trajectory integral and moment identity. No acquisition or
scoring functions from B45.15a are imported. The inherited B45.14 audit
modules load the project simulation dependencies. For a NumPy-only check
of stored observations and decisions run b4515_review.py.
"""
from pathlib import Path
import json
import numpy as np
from b4514_verify import truth, file_hash
from b4514_sensor_check import POINTS, GRID

ROOT = Path('b45/polarity')


def reconstruct(raw, law):
    bodies = truth(raw, law)
    mean = bodies.mean(axis=4, keepdims=True)
    centers = mean + (bodies - mean) * np.exp(1j * raw['rotation'][..., None, None])
    centers += (raw['jitter'][:, :, 0] + 1j * raw['jitter'][:, :, 1])[:, None, :, None, None]
    at = 0
    for i, (seed, h) in enumerate(zip(raw['seed'], raw['hom'])):
        counts = raw['counts'][i]
        data = np.zeros((counts.size, 19200), dtype=np.uint8)
        stop = at + int(counts.sum())
        data[np.repeat(np.arange(len(data)), counts.ravel()), raw['index'][at:stop]] = raw['pixels'][at:stop]
        observed = data.reshape(*counts.shape, 19200)
        at = stop
        assert np.count_nonzero(observed) == counts.sum()
        for camera in range(2):
            inv = np.linalg.inv(h[camera])
            a, b, z = inv @ POINTS
            xy = (a + 1j * b) / z
            sigma = np.sqrt(abs(np.linalg.det(inv) / z**3)) * (1.65 if law == 'Q' else 1.22)
            for t in range(9):
                pts = centers[i, :, t]
                gap = np.minimum(abs(xy - pts[0, 4, 0]), abs(xy - pts[0, 4, 1]))
                keep = gap <= .07 + sigma.max() / 2 + .08 * raw['width'][i, t] + 1e-10
                assert not observed[:, :, t, camera, ~keep].any()
                r = abs(xy[keep] - pts[..., None]).min(2)
                layer = np.clip((.07 + sigma[keep] / 2 - r) / sigma[keep], 0., 1.)
                if law == 'Q':
                    layer = layer * layer * (3 - 2 * layer)
                gray = np.rint(65535 * layer).astype('i8')
                # Sum and signed first moment of gray coverage. Do not flip the trajectory.
                term = 40 * gray.sum(1)
                moment = (gray * np.arange(-4, 5)[None, :, None]).sum(1)
                slope = 9 * raw['polarity'][i, t] * (1 - 2 * camera)
                ramp = np.stack([term + slope * moment,
                                 term + (1 if t < 5 else -1) * slope * moment]) / (360 * 65535.)
                u, v = GRID[:, keep]
                rng = np.random.default_rng([451406, int(seed), t, camera])
                gain = rng.uniform(120, 218) if law == 'Q' else rng.uniform(145, 202)
                phi = rng.uniform(0, 2 * np.pi)
                variation = (.25 if law == 'Q' else .12) * np.cos(.42 * u + .21 * v + phi)**5
                noise = rng.normal(0, 7.5 if law == 'Q' else 4., 19200)[keep]
                value = np.where(ramp > 0, np.rint(ramp * gain * (1 + variation) + noise), 0.)
                np.testing.assert_array_equal(value.clip(0, 255).astype('u1'),
                                              observed[:, :, t, camera][:, :, keep])
        yield observed
    assert at == len(raw['index']) == len(raw['pixels'])


def check_pair(x):
    """No hashing. Direct equality at each window is enough to prove packet equality."""
    identity = np.array_equal
    assert identity(x[0, 0, :5], x[0, 1, :5])
    assert identity(x[1, :, :5], x[0, :, :5])
    for slot in range(5, 9):
        for flag in (0, 1):
            assert identity(x[flag, 0, slot], x[1 - flag, 1, slot])
    # Independently enumerate every possible collision. A signature is an index
    # of an exact equal-byte class at each slot, assigning repeated images one ID.
    codes = np.zeros((2, 2, 4), int)
    for slot in range(4):
        symbols = []
        for execution in (0, 1):
            for world in (0, 1):
                value = x[execution, world, slot + 5].tobytes()
                if value not in symbols:
                    symbols.append(value)
                codes[execution, world, slot] = symbols.index(value)
    values = np.array([[codes[(m >> j) & 1, :, j] for j in range(4)] for m in range(16)])
    equal = (values[:, None, :, 0] == values[None, :, :, 1]).all(-1)
    assert np.diag(equal[:, ::-1]).all()
    count = [m.bit_count() for m in range(16)]
    radius = np.maximum.outer(count, count)[equal].min()
    return int(radius), int(equal.sum())


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    stats = {}
    for law in 'TQRJL':
        n = 0
        radius = []
        pairs = 0
        with np.load(ROOT / (law + '.npz')) as scored:
            diff, truth_out = scored['pixel_diff'], scored['truth']
        for j in range(8):
            with np.load(ROOT / 'bank' / f'{law}_{j:02d}.npz') as f:
                raw = dict(f)
            for r, x in enumerate(reconstruct(raw, law)):
                i = 80 * j + r
                n += x.size
                d = np.count_nonzero(x[0, :, 5:] != x[1, :, 5:], axis=(2, 3))
                np.testing.assert_array_equal(diff[i], d)
                if law in 'TQ':
                    v, num = check_pair(x)
                    radius.append(v)
                    pairs += num
                    assert v == (np.count_nonzero(d[0]) + 1) // 2
                    assert np.all(truth_out[i, :, 0] + truth_out[i, ::-1, 1] == 1)
        stats[law] = dict(gray=n, images=n // 19200, gray_differences=0,
                          collision_radius=np.bincount(radius, minlength=3).tolist() if radius else None,
                          equal_pairs=pairs)
        print(law, stats[law], flush=True)
    outcome = dict(scores=file_hash(ROOT / 'results.json'), laws=stats,
                   gray=sum(x['gray'] for x in stats.values()), differences=0)
    (ROOT / 'image_replay.json').write_text(json.dumps(outcome, indent=2) + '\n',
                                            encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
