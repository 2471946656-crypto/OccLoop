"""Bind query and potential decisions to signed command metadata and images alone."""
import numpy as np
from b4515_packets import read, compose
from b4515b_policy import policy, METHODS, TARGET, VOTES
from b4515b_grid import ROOT, FROZEN, LAWS, SHARD, N, raw_path, checked, models, npz, save, digest

FIELDS = ('counts', 'index', 'pixels', 'hom', 'width', 'polarity')


def compute(packets, patterns, model, ties):
    if set(packets) != set(FIELDS):
        raise ValueError('Camera fields only')
    b, _, w = packets['counts'].shape[:3]
    x = compose(read(packets), packets['width'], packets['polarity'], patterns)
    results = policy(x, model, ties)
    data = {k: v.reshape(b, len(patterns), w, *v.shape[1:]) for k, v in results.items()}
    if w == 2:
        for k in ('address', 'potential', 'routes', 'mask'):
            np.testing.assert_array_equal(data[k], data[k][:, ::-1, ::-1])
    return data


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    spec = checked()
    model, ties = models()
    files = [ROOT / 'design.npz']
    for law in LAWS:
        pieces = []
        for j in range(N // SHARD):
            path = raw_path(law, j)
            files.append(path)
            with np.load(path, allow_pickle=False) as f:
                camera = {k: f[k] for k in FIELDS}
            pieces.append(compute(camera, spec[law + '_patterns'], model, ties))
        f = ROOT / (law + '_potential.npz')
        npz(f, **{k: np.concatenate([x[k] for x in pieces]) for k in pieces[0]})
        files.append(f)
        print(law, 'pre-feedback tables', sum(x['mask'].size for x in pieces), flush=True)
        del pieces
    save(ROOT / 'bound.json', dict(source=FROZEN, target=TARGET, methods=METHODS,
         routes=[m for m in METHODS if m not in VOTES],
         sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in files}))


if __name__ == '__main__':
    main()
