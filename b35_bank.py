"""Matched cue triples, split by base trajectory, with shared hidden excursions."""
from b342 import (np, PERM, GRID, sample, bounds, render, extract, centers, cameras,
                  Path, ProcessPoolExecutor, sys, MODES)
from b31_scene import motion

ROOT = Path('b35')
SIZES = {700000:480,800000:120,900000:240,1000000:240}


def profile(t,base):
    r = np.clip(t,0,1)
    if base==900000:
        return np.sin(np.pi*r)**2*(.6+.8*r)
    if base==1000000:
        return 16*(r*(1-r))**2*np.cos(np.pi*r)
    return 16*(r*(1-r))**2


def triple(seed,base):
    rng = np.random.default_rng(seed+5800000)
    y = rng.integers(6)
    k = (y+rng.integers(1,6))%6
    t = np.arange(-300,801)*.002
    shape = profile(t,base)[:,None]
    for attempt in range(100):
        source = seed+attempt*1000
        p,_,_ = sample(source,1,True)
        params = np.stack([p,p,p])
        for q,j in zip(params[1:],(y,k)):
            u,v = (.30,.48) if base==1000000 else (.22,.40)
            q[2] += u*(q[1,PERM[j].argsort()]-q[0])
            q[3] += v*(q[1]-q[0,PERM[j]])
        if not all(bounds(q,PERM[y])[0] for q in params):
            continue
        paths = np.stack([motion(t,q,PERM[y]) for q in params])
        for _ in range(40):
            a = rng.uniform(-.10,.10,3)
            if abs(a).max()<.045:
                continue
            z = paths.copy()
            z[...,0] += shape*a
            d = np.linalg.norm(z-np.roll(z,1,axis=2),axis=-1).min()
            v = np.diff(z,axis=1)/.002
            speed = np.linalg.norm(v,axis=-1).max()
            acc = np.linalg.norm(np.diff(v,axis=1)/.002,axis=-1).max()
            if d>.120 and speed<1.65 and acc<8 and abs(z[...,0]).max()<.735:
                return source,y,k,params,a,[d,speed,acc]
    raise ValueError(seed)


def build(job):
    base,j,edge = job
    h = cameras(edge)
    inv = np.linalg.inv(h)
    rows = []
    for seed in range(base+j*60,base+j*60+60):
        src,y,k,params,a,limits = triple(seed,base)
        obs,x,frames = [],[],[]
        for p in params:
            main = render(seed,p,PERM[y],True,h,True)
            extra = render(seed,p,PERM[y],True,h,True,GRID,profile(GRID,base)[:,None]*a)
            obs.append(extract(main,h))
            x.append([centers(pair,inv) for pair in extra])
            frames.append(np.concatenate([main,extra]))
        rows.append((seed,src,y,k,params,a,limits,obs,x,frames))
    keys = 'seed source label decoy params amplitude limits observed centers frames'.split()
    np.savez_compressed(ROOT/f'{base}_{j}.npz',hom=h,**dict(zip(keys,map(np.stack,zip(*rows)))))
    print(base,j,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,[(b,j,Path(sys.argv[1])) for b,n in SIZES.items() for j in range(n//60)]))
