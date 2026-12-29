"""Fresh B45.15d carrier grids, raw observations and label-free DP tables."""
from pathlib import Path
import sys
import numpy as np
from b4515_grid import FROZEN, TIMES, PREVIOUS, masks, models, digest, npz, save
from b4515c_grid import OLD
from b4515c_potential import FIELDS, build

ROOT = Path('b45/gain')
HISTORY = (*OLD, Path('b45/local'))
SPLITS = {'fit': 'TRJ', 'test': 'TQRJL'}
N = {'fit': 320, 'test': 640}
CHUNK = 80


def design():
    models()
    with np.load(PREVIOUS / 'design.npz') as f:
        d = dict(hom=f['hom'], mass=f['mass'][1], taps=f['taps'], time=TIMES)
    for stage, (part, laws) in enumerate(SPLITS.items()):
        n = N[part]
        for j, law in enumerate(laws):
            prefix = f'{part}_{law}_'
            def perm(field):
                return np.stack([np.random.default_rng([451540, stage, j, field, k]).permutation(20)
                                 for k in range(n//20)])
            d[prefix+'seed'] = (1454800000 + stage*1000000 + j*100000 +
                                np.arange(n//20)[:, None]*100 + perm(0)).ravel()
            d[prefix+'slot'] = np.full(n, -1) if law in 'TQ' else perm(1).ravel() % 4
            d[prefix+'keep'] = perm(2).ravel() < (20 if part == 'fit' else 18)
            d[prefix+'patterns'] = masks(law)
    ids = np.concatenate([v for key, v in d.items() if key.endswith('_seed')])
    if len(ids) != len(np.unique(ids)):
        raise ValueError('Overlapping fit and test designs')
    for root in HISTORY:
        with np.load(root/'design.npz') as f:
            for key in f:
                if 'seed' in key.lower() and np.intersect1d(ids, f[key]).size:
                    raise ValueError('Reused carrier', root, key)
    return d


def checked():
    grid = design()
    with np.load(ROOT / 'design.npz') as f:
        if set(f) != set(grid):
            raise ValueError('Unexpected design')
        for k in grid:
            np.testing.assert_array_equal(f[k], grid[k])
    return grid


def spec(grid, part, law):
    return {k: grid[f'{part}_{law}_{k}'] for k in ('seed', 'slot', 'keep', 'patterns')}


def shard(part, law, j):
    return ROOT / part / 'bank' / f'{law}_{j:02d}.npz'


def capture_bank(part):
    from b4515_bank import capture
    grid = checked()
    base = ROOT / part
    if part == 'test':
        if not (ROOT/'model.json').is_file():
            raise ValueError('Freeze model before test acquisition')
        from b4515d_fit import read_model
        read_model()
    if (base/'bound.json').exists():
        raise FileExistsError('Bound bank already exists')
    (base/'bank').mkdir(parents=True, exist_ok=True)
    for law in SPLITS[part]:
        sets = spec(grid, part, law)
        for j in range(N[part]//CHUNK):
            out = shard(part, law, j)
            sl = slice(j*CHUNK, (j+1)*CHUNK)
            data = {k: sets[k][sl] for k in ('seed', 'keep', 'slot')}
            if out.exists():
                with np.load(out) as f:
                    for key in data:
                        np.testing.assert_array_equal(f[key], data[key])
                    if f['counts'].sum() != f['pixels'].size or f['pixels'].size != f['index'].size:
                        raise ValueError('Partial image shard')
                continue
            batch = [capture(int(v), law, int(s), grid['hom'])
                     for v, s in zip(data['seed'], data['slot'])]
            table = {k: (np.concatenate if k in ('pixels', 'index') else np.stack)(
                     [item[k] for item in batch]) for k in batch[0]}
            npz(out, **table, keep=data['keep'])
            print(out, flush=True)


def tables(part):
    grid = checked()
    base = ROOT / part
    manifest = base/'bound.json'
    if manifest.exists():
        raise FileExistsError(manifest)
    files = [ROOT/'design.npz']
    args = models()
    if part == 'test':
        from b4515d_fit import read_model
        from b4515d_policy import infer, inputs
        model = read_model()
        files.append(ROOT/'model.json')
    for law in SPLITS[part]:
        cases = spec(grid, part, law)
        blocks = []
        for j in range(N[part]//CHUNK):
            path = shard(part, law, j)
            with np.load(path) as f:
                block = build({k: f[k] for k in FIELDS}, cases['patterns'], *args)
            if part == 'test':
                gate = infer(inputs(block), model)
                if law in 'TQ':
                    for value in gate.values():
                        np.testing.assert_array_equal(value, value[:, ::-1, ::-1])
                block.update(gate)
            blocks.append(block)
            files.append(path)
        name = base/f'{law}_potential.npz'
        npz(name, **{k: np.concatenate([v[k] for v in blocks]) for k in blocks[0]})
        files.append(name)
        print(part, law, sum(b['address'].size for b in blocks), flush=True)
        del blocks
    save(manifest, dict(stage=part, source=FROZEN,
         sha256={v.relative_to(ROOT).as_posix(): digest(v) for v in files}))


def verify_bank(part):
    import json
    file = ROOT / part / 'bound.json'
    lock = json.loads(file.read_bytes())
    assert lock['source'] == FROZEN and lock['stage'] == part
    expected = 1 + int(part == 'test') + len(SPLITS[part])*(N[part]//CHUNK + 1)
    assert len(lock['sha256']) == expected
    for name, h in lock['sha256'].items():
        assert digest(ROOT / name) == h, name
    return digest(file)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    stage = sys.argv[1]
    if stage == 'design':
        ROOT.mkdir(parents=True, exist_ok=True)
        name = ROOT / 'design.npz'
        if not name.exists():
            npz(name, **design())
        checked()
        print(digest(name))
    elif stage in SPLITS:
        capture_bank(stage)
        tables(stage)
        print(verify_bank(stage))
    else:
        raise SystemExit('Use design, fit or test')
