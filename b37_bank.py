"""Fresh dual-view jobs. Smooth drift changes cue direction within the motion generator."""
from b36_bank import (np,PERM,GRID,render,cameras,centers,extract,triple,profile,sys,
                      Path,ProcessPoolExecutor)
from b31_scene import motion

ROOT = Path('b37')
RUNS = 20


def build(job):
    j,edge = job
    h = cameras(edge)
    inv = np.linalg.inv(h)
    rows = []
    kind = (900000,1000000)[(j//2)%2]
    time = np.arange(-300,801)*.002
    drift = np.r_[np.zeros(20),np.arange(1,41)/41,np.ones(20)]
    if j%2:
        drift = 1-drift
    for i,mix in enumerate(np.r_[np.zeros(40),np.ones(40),drift]):
        seed = 8000000+j*100000+i
        for attempt in range(10):
            draw = seed+attempt*160
            # Different residue classes for retries, no overlap with another job.
            if attempt>=6:
                raise ValueError(seed)
            src,y,k,params,a,_ = triple(draw,kind)
            p = (1-mix)*params[1]+mix*params[2]
            path = motion(time,p,PERM[y])
            path[:,:,0] += profile(time,kind)[:,None]*a
            d = np.linalg.norm(path-np.roll(path,1,axis=1),axis=-1).min()
            v = np.diff(path,axis=0)/.002
            speed = np.linalg.norm(v,axis=-1).max()
            acc = np.linalg.norm(np.diff(v,axis=0)/.002,axis=-1).max()
            if d>.120 and speed<1.65 and acc<8 and abs(path[:,:,0]).max()<.735:
                break
        main = render(seed,p,PERM[y],True,h,True)
        extra = render(seed,p,PERM[y],True,h,True,GRID,profile(GRID,kind)[:,None]*a)
        rows.append((seed,src,y,k,mix,p,a,[d,speed,acc],extract(main,h),
                     [centers(pair,inv) for pair in extra],np.concatenate([main,extra])))
    keys = 'seed source label decoy mix params amplitude limits observed centers frames'.split()
    np.savez_compressed(ROOT/f'run{j}.npz',hom=h,**dict(zip(keys,map(np.stack,zip(*rows)))))
    print(j,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,[(j,Path(sys.argv[1])) for j in range(RUNS)]))
