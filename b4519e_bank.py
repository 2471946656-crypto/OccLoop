"""Build compact training records. No access to the new validation image bank."""
import argparse
from hashlib import sha256
from time import perf_counter
import numpy as np
import b4519c_score as reference
from b4518_core import save, same, load
from b4519e_source import (HERE, SPLITS, FIT, CASE, setup, part, images, prefix, previous)
from b4519e_meter import features


def sets():
    for split in ('fit', 'dev'):
        for j in range(SPLITS[split][2]):
            for law in FIT:
                yield split, j, law, HERE/f'{split}_{j:02d}_{law}.npz'


def experiment(split, j, law, grid, role, spec, nets):
    if split == 'test' or law not in list(FIT):
        raise ValueError('Training only')
    sub = part(split, j, law)
    raw = images(split, j, law, grid)
    symbols = reference.old.symbols(raw)
    records = []
    h = sha256()
    for name in ('white', 'entry', 'counts', 'index', 'pixels', 'link', 'hom', 'polarity', 'width'):
        h.update(raw[name].tobytes())
    for b in range(2):
        out = previous.frozen(raw, b, nets, role, spec)
        z, x = features(*prefix(raw, out), spec['Joint'])
        same(z, out['timings'][:, 3])
        _, guard, p = reference.evaluate(raw, out, b, law, symbols)
        answer = out['joint'][:, :, -1]
        assert (out['mask'][..., None] & (1 << answer)).all()
        error = answer != p['y'][:, None, None]
        # Axes: row, schedule (early, late), reply noise (normal, flipped).
        pair = np.where(p['status'][..., None], error[..., ::-1], error)
        assert pair.shape == (len(CASE[0]), 2, 2)
        records.append(dict(z=z, x=x, pair=pair, guard=guard['failed']))
    return dict(**sub, image_hash=np.frombuffer(h.digest(), 'u1'),
                **{k:np.stack([r[k] for r in records]) for k in records[0]})


def build(redo):
    grid, role, spec = setup()
    nets = previous.networks()
    for split, j, law, path in sets():
        t = perf_counter()
        if redo or not path.exists():
            result = experiment(split, j, law, grid, role, spec, nets)
            if not path.exists():
                save(path, **result)
            copy = load(path)
            for name, value in result.items():
                same(copy[name], value)
        bank = load(path)
        for k, v in part(split, j, law).items():
            same(bank[k], v)
        assert bank['x'].shape == (2, 10240, 4)
        print('RISK_BANK', split, j, law, 'flags', bank['guard'].sum(),
              round(perf_counter()-t, 2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--redo', action='store_true')
    build(ap.parse_args().redo)
