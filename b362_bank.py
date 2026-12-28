"""One condition per new source family. Collection order is not stream order."""
from b36_bank import (ROOT, np, PERM, GRID, sample, render, cameras, centers, extract,
                      triple, profile, perturb, offset, sys, Path, ProcessPoolExecutor)


def build(job):
    j,edge = job
    h = cameras(edge)
    inv = np.linalg.inv(h)
    rows = []
    kind = 900000 if j%2==0 else 1000000
    for i in range(100):
        # Disjoint source ranges despite rejection sampling in steps of 1000.
        seed = 2000000+j*100000+i
        mode = i//25
        if mode==3:
            p,labels,_ = sample(seed,0,seed%2==1)
            src,y = seed,labels[0]
            a,limits = perturb(seed,p,PERM[y])
            delta = offset(GRID,a)
        else:
            src,y,_,params,a,limits = triple(seed,kind)
            p = params[mode]
            delta = profile(GRID,kind)[:,None]*a
        shift = mode!=3 or seed%2==1
        main = render(seed,p,PERM[y],True,h,shift)
        extra = render(seed,p,PERM[y],True,h,shift,GRID,delta)
        rows.append((seed,src,y,p,a,limits,extract(main,h),[centers(f,inv) for f in extra],
                     np.concatenate([main,extra])))
    keys = 'seed source label params amplitude limits observed centers frames'.split()
    np.savez_compressed(ROOT/f'run{j}.npz',hom=h,**dict(zip(keys,map(np.stack,zip(*rows)))))
    print(j,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,[(j,Path(sys.argv[1])) for j in range(12)]))
