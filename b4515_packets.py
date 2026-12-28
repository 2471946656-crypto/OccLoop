"""Decode stereo observations, compose blind one-packet inputs, then attach truth."""
import numpy as np
from b4514_evidence import measure
from b4514_packets import references
from b4515_grid import bits, masks
from b4515_rank import infer


def read(bank):
    """Measure each integrated pair locally, with no cross-window operation."""
    b, _, worlds = bank['counts'].shape[:3]
    counts = bank['counts'].reshape(-1, 9, 2)
    h = np.repeat(bank['hom'], 2 * worlds, axis=0)
    stats = []
    start = 0
    for i in range(0, len(counts), 16):
        c = counts[i:i + 16]
        end = start + int(c.sum())
        stats.append(measure(c, bank['index'][start:end], bank['pixels'][start:end], h[i:i + 16]))
        start = end
    if start != len(bank['index']) or start != len(bank['pixels']):
        raise ValueError('Bad frame lengths')
    return {k: np.concatenate([chunk[k] for chunk in stats]).reshape(b, 2, worlds, 9, *v.shape[2:])
            for k, v in stats[0].items()}


def compose(measured, width, polarity, patterns):
    """Pick one and only one measured stereo reading at each of nine windows."""
    b, _, w = measured['center'].shape[:3]
    n = b * len(patterns) * w
    selection = (np.arange(b)[:, None, None, None], bits(patterns)[None, :, None, :].astype(int),
                 np.arange(w)[None, None, :, None], np.arange(9)[None, None, None, :])
    out = {k: v[selection].reshape(n, 9, *v.shape[4:]) for k, v in measured.items()}
    out.update(width=np.repeat(width, len(patterns) * w, 0),
               polarity=np.repeat(polarity, len(patterns) * w, 0))
    return out


def pixel_diagnostic(bank):
    """Bytewise comparison, both cameras jointly. Never passed into infer()."""
    counts = bank['counts']
    distance = []
    pos = 0
    for c in counts:
        end = pos + int(c.sum())
        row = np.repeat(np.arange(c.size), c.ravel())
        dense = np.zeros((c.size, 19200), 'u1')
        dense[row, bank['index'][pos:end]] = bank['pixels'][pos:end]
        x = dense.reshape(*c.shape, 19200)
        np.testing.assert_array_equal(x[0, :, :5], x[1, :, :5])
        if c.shape[1] == 2:
            np.testing.assert_array_equal(x[0], x[1, ::-1])
        distance.append(np.count_nonzero(x[0, :, 5:] != x[1, :, 5:], axis=(-2, -1)))
        pos = end
    return np.stack(distance)


def score(bank, law, model, ties):
    pattern = masks(law)
    b, _, w = bank['counts'].shape[:3]
    obs = compose(read(bank), bank['width'], bank['polarity'], pattern)
    result = infer(obs, model, ties)
    # Only the evaluation below uses world states, masks or release membership.
    audit = dict(center=obs['center'], envelope=np.repeat(bank['envelope'], len(pattern) * w, 0))
    for key in ['actual', 'rotation']:
        a = bank[key]
        audit[key] = np.repeat(a[:, None], len(pattern), 1).reshape(-1, *a.shape[2:])
    result.update(references(audit), center=obs['center'])
    grouped = {k: a.reshape(b, len(pattern), w, *a.shape[1:]) for k, a in result.items()}
    grouped.update(pixel_diff=pixel_diagnostic(bank), seed=bank['seed'], keep=bank['keep'])
    if w == 2:
        # The opposite carrier world under the complementary four-bit mask
        # must produce the same decision while truth is interchanged.
        for key in ('answers', 'timing', 'routes', 'mask'):
            np.testing.assert_array_equal(grouped[key], grouped[key][:, ::-1, ::-1])
        assert (grouped['truth'] + grouped['truth'][:, ::-1, ::-1] == 1).all()
    return grouped
