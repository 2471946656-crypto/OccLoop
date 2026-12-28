"""Lossless paired ramp readouts with both possible executions of each command."""
import numpy as np
from b4514_bank import sample_motion, setup, integrate
from b4514_grid import pack
from b4515_grid import N, SHARD, LAWS, ROOT, bank, design, npz


def capture(seed, law, slot, base):
    fields, sensed = sample_motion(seed, law, slot)
    h, _ = setup(seed, 2, True, base)
    # Reverse the within-window taps at the optics, not a decoded feature.
    # For any temporal weights w, sum w[i]*I[-i] = sum w[-i]*I[i].
    opposite = sensed.copy()
    opposite[:, 5:] = sensed[:, 5:, ::-1]
    together = np.concatenate([sensed, opposite], axis=0)
    rendered = integrate(seed, h, together, fields['polarity'], law == 'Q')
    images = rendered[1].reshape(2, len(sensed), 9, 2, 120, 160)
    np.testing.assert_array_equal(images[0, :, :5], images[1, :, :5])
    return dict(seed=seed, slot=slot, hom=h, **fields, **pack(images))


def build(spec, law, j):
    out = bank(law, j)
    cut = slice(j * SHARD, (j + 1) * SHARD)
    seeds, slots, keep = (spec[law + '_' + name][cut] for name in ('seed', 'slot', 'keep'))
    if out.exists():
        with np.load(out) as f:
            for key, ref in [('seed', seeds), ('slot', slots), ('keep', keep)]:
                np.testing.assert_array_equal(f[key], ref)
            if f['counts'].sum() != len(f['pixels']) or len(f['index']) != len(f['pixels']):
                raise ValueError('Incomplete shutter packet')
        return 'verified'
    rows = [capture(int(seed), law, int(slot), spec['hom']) for seed, slot in zip(seeds, slots)]
    data = {name: (np.concatenate if name in ('index', 'pixels') else np.stack)(
        [row[name] for row in rows]) for name in rows[0]}
    npz(out, keep=keep, **data)
    return 'created'


if __name__ == '__main__':
    expected = design()
    with np.load(ROOT / 'design.npz') as d:
        for name, item in expected.items():
            np.testing.assert_array_equal(d[name], item)
    (ROOT / 'bank').mkdir(exist_ok=True)
    for law in LAWS:
        for j in range(N // SHARD):
            print(law, j, build(expected, law, j), flush=True)
