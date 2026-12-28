"""Fresh matched triples and ordinary trajectories from the locked B34/35 renderers."""
from b35_bank import (np,PERM,GRID,render,extract,centers,cameras,Path,ProcessPoolExecutor,
                      sys,MODES,triple,profile,sample)
from b34_bank import perturb,offset

ROOT = Path('b36')
# Family count and B35 displacement profile, None means ordinary B34.
BANKS = {1200000:(420,700000),1300000:(600,None),
         1400000:(120,700000),1500000:(240,None),
         1600000:(240,900000),1700000:(240,1000000),1800000:(600,None)}


def build(job):
    base,j,edge = job
    kind = BANKS[base][1]
    h = cameras(edge)
    inv = np.linalg.inv(h)
    rows = []
    for seed in range(base+j*60,base+j*60+60):
        shift = kind is not None or seed%2==1
        if kind is None:
            p,labels,_ = sample(seed,0,shift)
            src,y,k,params = seed,labels[0],-1,p[None]
            a,limits = perturb(seed,p,PERM[y])
            delta = offset(GRID,a)
        else:
            src,y,k,params,a,limits = triple(seed,kind)
            delta = profile(GRID,kind)[:,None]*a
        obs,x,frames = [],[],[]
        for p in params:
            main = render(seed,p,PERM[y],True,h,shift)
            extra = render(seed,p,PERM[y],True,h,shift,GRID,delta)
            obs.append(extract(main,h))
            x.append([centers(pair,inv) for pair in extra])
            frames.append(np.concatenate([main,extra]))
        rows.append((seed,src,y,k,params,a,limits,obs,x,frames))
    keys = 'seed source label decoy params amplitude limits observed centers frames'.split()
    np.savez_compressed(ROOT/f'{base}_{j}.npz',hom=h,**dict(zip(keys,map(np.stack,zip(*rows)))))
    print(base,j,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,[(b,j,Path(sys.argv[1])) for b,(n,_) in BANKS.items() for j in range(n//60)]))
