"""B45.15c fresh motion groups and matched camera captures. No fitting."""
from pathlib import Path
import sys
import numpy as np
from b4515_grid import N, SHARD, LAWS, masks, models, PREVIOUS, TIMES, npz, digest

ROOT = Path('b45/local')
OLD = tuple(Path('b45') / s for s in ('', 'arrow', 'certainty', 'clock', 'horizon', 'lenses',
                                       'polarity', 'readback', 'rotor', 'translation',
                                       'trios', 'turns', 'turns/guard'))


def raw_path(law, j):
    return ROOT / 'bank' / f'{law}_{j:02d}.npz'


def design():
    models()
    with np.load(PREVIOUS / 'design.npz') as f:
        grid = dict(hom=f['hom'], mass=f['mass'][1], taps=f['taps'], time=TIMES)
    for i, law in enumerate(LAWS):
        def perm(j):
            return np.stack([np.random.default_rng([451530, i, j, block]).permutation(20)
                             for block in range(N // 20)])
        grid[law + '_seed'] = (1453700000 + 100000*i +
                              100*np.arange(N // 20)[:, None] + perm(0)).ravel()
        grid[law + '_slot'] = np.full(N, -1) if law in 'TQ' else perm(1).ravel() % 4
        grid[law + '_keep'] = perm(2).ravel() < 18
        grid[law + '_patterns'] = masks(law)
    ids = np.concatenate([grid[k + '_seed'] for k in LAWS])
    if len(np.unique(ids)) != N * len(LAWS):
        raise ValueError('Repeated seed')
    for previous in OLD:
        with np.load(previous / 'design.npz') as f:
            for k in f:
                if 'seed' in k.lower() and np.intersect1d(f[k], ids).size:
                    raise ValueError('Reused group', previous, k)
    return grid


def checked():
    grid = design()
    with np.load(ROOT / 'design.npz') as f:
        if set(f.files) != set(grid):
            raise ValueError('Fields changed')
        for name, expected in grid.items():
            np.testing.assert_array_equal(f[name], expected)
    return grid


def render():
    from b4515_bank import capture
    d = checked()
    (ROOT / 'bank').mkdir(exist_ok=True)
    for law in LAWS:
        for j in range(N // SHARD):
            name = raw_path(law, j)
            sl = slice(j*SHARD, (j+1)*SHARD)
            group = {k: d[law + '_' + k][sl] for k in ('keep', 'slot', 'seed')}
            if name.exists():
                with np.load(name) as f:
                    for key, value in group.items():
                        np.testing.assert_array_equal(f[key], value)
                    if f['counts'].sum() != len(f['index']) or len(f['pixels']) != len(f['index']):
                        raise ValueError('Partial shard')
                continue
            items = [capture(int(i), law, int(slot), d['hom'])
                     for i, slot in zip(group['seed'], group['slot'])]
            arrays = {k: (np.concatenate if k in ('index', 'pixels') else np.stack)(
                      [v[k] for v in items]) for k in items[0]}
            npz(name, **arrays, keep=group['keep'])
            print(name, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['design']:
        ROOT.mkdir(exist_ok=True)
        name = ROOT / 'design.npz'
        if not name.exists():
            npz(name, **design())
        checked()
        print(digest(name))
    elif sys.argv[1:] == ['render']:
        render()
    else:
        raise SystemExit('Use design or render')
