"""V003 projections, fresh identities, alternative lateral generator in transfer bank."""
from b33_bank import (sample,render,PERM,GRID,cameras,extract,Path,np,sys,
                      ProcessPoolExecutor,centers,perturb,offset)
from b31_scene import motion

ROOT = Path('b34')
BANKS = (460000,470000,480000,490000)


def wave(t):
    r = np.clip(t,0,1)
    return (np.sin(np.pi*r)**2*(.75+.5*r))[:,None]


def alternate(seed,p,perm):
    rng = np.random.default_rng(seed+3800000)
    t = np.arange(-300,801)*.002
    path = motion(t,p,perm)
    shape = wave(t)
    for _ in range(4000):
        a = rng.uniform(-.13,.13,3)
        if np.max(abs(a))<.05:
            continue
        trial = path.copy()
        trial[:,:,0] += shape*a
        d = np.linalg.norm(trial-np.roll(trial,1,axis=1),axis=-1).min()
        v = np.diff(trial,axis=0)/.002
        speed = np.linalg.norm(v,axis=-1).max()
        acc = np.linalg.norm(np.diff(v,axis=0)/.002,axis=-1).max()
        if d>.120 and speed<1.65 and acc<8 and abs(trial[:,:,0]).max()<.735:
            return a,(d,speed,acc)
    raise ValueError(seed)


def build(job):
    base,j,edge = job
    h = cameras(edge)
    inv = np.linalg.inv(h)
    rows = []
    transfer = base==490000
    for seed in range(base+120*j,base+120*j+120):
        shift = transfer or seed%2==1
        p,labels,_ = sample(seed,int(transfer),shift)
        label = np.random.default_rng(seed+990000).integers(6) if transfer else labels[0]
        perm = PERM[label]
        a,limits = (alternate if transfer else perturb)(seed,p,perm)
        delta = wave(GRID)*a if transfer else offset(GRID,a)
        main = render(seed,p,perm,True,h,shift)
        extra = render(seed,p,perm,True,h,shift,GRID,delta)
        rows.append((seed,label,p,a,limits,extract(main,h),[centers(f,inv) for f in extra],
                     np.concatenate([main,extra])))
    keys = 'seed label params amount limits observed centers frames'.split()
    np.savez_compressed(ROOT/f'{base}_{j}.npz',hom=h,**dict(zip(keys,map(np.stack,zip(*rows)))))
    print(base,j,flush=True)


if __name__=='__main__':
    jobs = [(b,j,Path(sys.argv[1])) for b in BANKS for j in range(10 if b==460000 else 5)]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,jobs))
