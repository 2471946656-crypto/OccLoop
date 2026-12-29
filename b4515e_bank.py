"""B45.15e disjoint carrier grid, sparse camera archive and pre-reply predictions."""
import json
import sys
import numpy as np
from b4515_grid import LAWS, N, SHARD, TIMES, PREVIOUS, FROZEN, masks, models, digest, npz, save
from b4515_bank import capture
from b4515c_potential import FIELDS, build
from b4515d_bank import HISTORY, ROOT as PRIOR
from b4515d_policy import inputs
from b4515e_policy import METHODS, PROPOSALS, MAPS, CELLS, infer
from b4515e_fit import ROOT, previous, read_pair, ORIGINAL


def design():
    models()
    with np.load(PREVIOUS/'design.npz') as f:
        grid = dict(hom=f['hom'], time=TIMES, taps=f['taps'], mass=f['mass'][1])
    assert N == 640 and SHARD == 80 and LAWS == 'TQRJL'
    for j, law in enumerate(LAWS):
        def perm(tag):
            return np.stack([np.random.default_rng([451550, j, tag, b]).permutation(20)
                             for b in range(N//20)])
        grid[law+'_seed'] = (1457000000+j*100000+100*np.arange(N//20)[:, None]+perm(0)).ravel()
        grid[law+'_keep'] = perm(1).ravel() < 18
        grid[law+'_slot'] = np.full(N, -1) if law in 'TQ' else perm(2).ravel() % 4
        grid[law+'_patterns'] = masks(law)
    ids = np.concatenate([grid[t+'_seed'] for t in LAWS])
    if np.unique(ids).size != N*5:
        raise ValueError('Duplicate group')
    for old in (*HISTORY, PRIOR):
        with np.load(old/'design.npz') as f:
            for k in f:
                if 'seed' in k.lower() and np.intersect1d(f[k], ids).size:
                    raise ValueError('Duplicate historical group', old, k)
    return grid


def checked():
    expected = design()
    with np.load(ROOT/'design.npz') as f:
        assert set(f.files) == set(expected)
        for k, v in expected.items():
            np.testing.assert_array_equal(f[k], v)
    return expected


def shard(law, j):
    return ROOT/'bank'/f'{law}_{j:02d}.npz'


def acquire(law, j, grid):
    out = shard(law, j)
    sl = slice(j*SHARD, (j+1)*SHARD)
    z = {k: grid[law+'_'+k][sl] for k in ['seed','keep','slot']}
    if not out.exists():
        batch = [capture(int(i), law, int(k), grid['hom']) for i,k in zip(z['seed'], z['slot'])]
        packed = {k: (np.concatenate if k in ('pixels','index') else np.stack)(
                  [record[k] for record in batch]) for k in batch[0]}
        npz(out, keep=z['keep'], **packed)
    with np.load(out) as f:
        for k, v in z.items():
            np.testing.assert_array_equal(f[k], v)
        assert f['counts'].sum() == len(f['index']) == len(f['pixels'])
        return {k: f[k] for k in FIELDS}


def predict(raw, patterns, pair, baseline, meter):
    d = build(raw, patterns, *meter)
    d.update(infer(inputs(d), pair, baseline))
    if d['mask'].shape[2] == 2:
        for v in d.values():
            np.testing.assert_array_equal(v, v[:, ::-1, ::-1])
    return d


def freeze():
    grid = checked()
    pair, baseline, meter = read_pair(), previous(), models()
    if (ROOT/'bound.json').exists():
        raise FileExistsError('Frozen bank')
    (ROOT/'bank').mkdir(exist_ok=True)
    paths = [ROOT/'design.npz', ROOT/'model.json']
    for law in LAWS:
        out = ROOT/f'{law}_potential.npz'
        data = []
        for j in range(N//SHARD):
            raw = acquire(law, j, grid)
            paths.append(shard(law, j))
            if not out.exists():
                data.append(predict(raw, grid[law+'_patterns'], pair, baseline, meter))
            print(law, (j+1)*SHARD, flush=True)
        if data:
            npz(out, **{k: np.concatenate([v[k] for v in data]) for k in data[0]})
        with np.load(out) as f:
            assert f['table'].shape == (N, len(grid[law+'_patterns']), 2 if law in 'TQ' else 1, len(METHODS), 2)
        paths.append(out)
        del data
    save(ROOT/'bound.json', dict(source=FROZEN, previous=ORIGINAL, methods=METHODS,
         proposals=PROPOSALS, maps=MAPS, cells=CELLS,
         sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in paths}))


def verify():
    bound = json.loads((ROOT/'bound.json').read_bytes())
    assert bound['methods'] == METHODS and bound['maps'] == MAPS and bound['cells'] == CELLS
    assert bound['source'] == FROZEN and bound['previous'] == ORIGINAL
    assert len(bound['sha256']) == 47
    for name, h in bound['sha256'].items():
        assert digest(ROOT/name) == h
    return digest(ROOT/'bound.json')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if sys.argv[1:] == ['design']:
        out = ROOT/'design.npz'
        if not out.exists():
            npz(out, **design())
        checked()
        print(digest(out))
    elif sys.argv[1:] == ['freeze']:
        freeze()
        print(verify())
    else:
        raise SystemExit('Use design or freeze')
