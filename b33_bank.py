"""Fresh twin banks from V003 projections with B32.2 hidden excursions."""
from b322 import (sample, render, PERM, GRID, cameras, extract, Path, np, sys,
                  ProcessPoolExecutor, centers, perturb, offset)

ROOT = Path('b33')
BANKS = (410000, 420000, 430000)


def build(job):
    base, j, edge = job
    h = cameras(edge)
    inv = np.linalg.inv(h)
    rows = []
    for seed in range(base+120*j, base+120*j+120):
        shift = base in (430000,450000) or (base == 410000 and seed % 2 == 1)
        p, labels, _ = sample(seed, 0, shift)
        label = labels[0]
        perm = PERM[label]
        a, limits = perturb(seed, p, perm)
        main = render(seed,p,perm,True,h,shift)
        extra = render(seed,p,perm,True,h,shift,GRID,offset(GRID,a))
        rows.append((seed,label,p,a,limits,extract(main,h),[centers(f,inv) for f in extra],
                     np.concatenate([main,extra])))
    keys = 'seed label params amount limits observed centers frames'.split()
    np.savez_compressed(ROOT/f'{base}_{j}.npz', hom=h, **dict(zip(keys,map(np.stack,zip(*rows)))))
    print(base,j,flush=True)


if __name__ == '__main__':
    jobs = [(b,j,Path(sys.argv[1])) for b in BANKS for j in range(10 if b==410000 else 5)]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,jobs))
