"""Compose camera inputs and bind potential answers before attaching any truth."""
import numpy as np
from b4515_grid import models, FROZEN, LAWS, N, SHARD, npz, digest, save
from b4515_packets import read, compose
from b4515c_grid import ROOT, raw_path, checked
from b4515c_policy import policy, ROUTES, METHODS

FIELDS = ('counts', 'index', 'pixels', 'hom', 'width', 'polarity')


def build(raw, patterns, model, ties):
    if set(raw) != set(FIELDS):
        raise ValueError('Only camera fields allowed')
    b, _, w = raw['counts'].shape[:3]
    packed = compose(read(raw), raw['width'], raw['polarity'], patterns)
    data = policy(packed, model, ties)
    tables = {k: v.reshape(b, len(patterns), w, *v.shape[1:]) for k, v in data.items()}
    if w == 2:
        for k in tables:
            np.testing.assert_array_equal(tables[k], tables[k][:, ::-1, ::-1])
    return tables


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    grid = checked()
    args = models()
    names = [ROOT / 'design.npz']
    for law in LAWS:
        pieces = []
        for j in range(N // SHARD):
            path = raw_path(law, j)
            names.append(path)
            with np.load(path) as f:
                raw = {k: f[k] for k in FIELDS}
            pieces.append(build(raw, grid[law + '_patterns'], *args))
        out = ROOT / f'{law}_potential.npz'
        npz(out, **{k: np.concatenate([a[k] for a in pieces]) for k in pieces[0]})
        names.append(out)
        print(law, 'packets', sum(p['mask'].size for p in pieces), flush=True)
        del pieces
    save(ROOT / 'bound.json', dict(source=FROZEN, methods=METHODS, routes=ROUTES,
         sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in names}))


if __name__ == '__main__':
    main()
