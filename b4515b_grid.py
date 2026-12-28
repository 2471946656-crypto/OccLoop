"""Independent B45.15b groups. Reuse B45.15a optics, never its scores or images."""
from pathlib import Path
import sys
import numpy as np
from b4515_grid import LAWS, N, SHARD, masks, models, FROZEN, PREVIOUS, TIMES, npz, save, digest

ROOT = Path('b45/readback')
OLD = [PREVIOUS, Path('b45/turns'), Path('b45/turns/guard'), Path('b45/polarity')]


def raw_path(law, j):
    return ROOT / 'bank' / f'{law}_{j:02d}.npz'


def design():
    models()
    with np.load(PREVIOUS / 'design.npz') as f:
        d = dict(hom=f['hom'], mass=f['mass'][1], taps=f['taps'], time=TIMES)
    for i, law in enumerate(LAWS):
        def draw(c):
            return np.stack([np.random.default_rng([451520 + c, i, block]).permutation(20)
                             for block in range(N // 20)])
        d[law + '_seed'] = (1452600000 + 100000*i +
                            100*np.arange(N // 20)[:, None] + draw(0)).ravel()
        d[law + '_slot'] = np.full(N, -1) if law in 'TQ' else draw(1).ravel() % 4
        d[law + '_keep'] = draw(2).ravel() < 18
        d[law + '_patterns'] = masks(law)
    ids = np.concatenate([d[k + '_seed'] for k in LAWS])
    if len(np.unique(ids)) != N * len(LAWS):
        raise ValueError('Repeated group ID')
    for previous in OLD:
        with np.load(previous / 'design.npz') as f:
            for k in f:
                if 'seed' in k and np.intersect1d(f[k], ids).size:
                    raise ValueError('Overlapping old groups', previous, k)
    return d


def checked():
    d = design()
    with np.load(ROOT / 'design.npz') as f:
        if set(f.files) != set(d):
            raise ValueError('Design fields changed')
        for name, value in d.items():
            np.testing.assert_array_equal(f[name], value)
    return d


def render():
    from b4515_bank import capture
    d = checked()
    (ROOT / 'bank').mkdir(exist_ok=True)
    for law in LAWS:
        for j in range(N // SHARD):
            out = raw_path(law, j)
            s = slice(j*SHARD, (j+1)*SHARD)
            spec = {k: d[law + '_' + k][s] for k in ('keep', 'slot', 'seed')}
            if out.exists():
                with np.load(out) as f:
                    for k, v in spec.items():
                        np.testing.assert_array_equal(f[k], v)
                    if f['counts'].sum() != len(f['pixels']) or len(f['index']) != len(f['pixels']):
                        raise ValueError('Partial camera record')
                continue
            batch = [capture(int(seed), law, int(slot), d['hom'])
                     for seed, slot in zip(spec['seed'], spec['slot'])]
            columns = {k: (np.concatenate if k in ('pixels', 'index') else np.stack)(
                       [row[k] for row in batch]) for k in batch[0]}
            npz(out, **columns, keep=spec['keep'])
            print(out, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['design']:
        ROOT.mkdir(exist_ok=True)
        npz(ROOT / 'design.npz', **design())
        print(digest(ROOT / 'design.npz'))
    elif sys.argv[1:] == ['render']:
        render()
    else:
        raise SystemExit('Use design or render')
