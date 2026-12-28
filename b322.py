"""A paired change to lateral trajectories within the hidden interval only."""
from b32_bank import ROOT,sample,render,PERM,GRID,cameras,extract,Path,np,sys,ProcessPoolExecutor
from b32_points import centers
from b31_scene import motion


def offset(t,amount):
    r = np.clip(t,0,1)
    return 16*(r*(1-r))[:,None]**2*amount


def perturb(seed,p,perm):
    rng = np.random.default_rng(seed+2600000)
    t = np.arange(-300,801)*.002
    path = motion(t,p,perm)
    for _ in range(3000):
        amount = rng.uniform(-.15,.15,3)
        if np.max(np.abs(amount))<.075:
            continue
        trial = path.copy()
        trial[:,:,0] += offset(t,amount)
        dist = np.linalg.norm(trial-np.roll(trial,1,axis=1),axis=-1).min()
        v = np.diff(trial,axis=0)/.002
        speed = np.linalg.norm(v,axis=-1).max()
        accel = np.linalg.norm(np.diff(v,axis=0)/.002,axis=-1).max()
        if dist>.120 and speed<1.65 and accel<8 and np.abs(trial[:,:,0]).max()<.735:
            return amount,(dist,speed,accel)
    raise ValueError(seed)


def build(j,edge):
    hom = cameras(edge)
    rows,frames = [],[]
    for seed in range(400000+120*j,400120+120*j):
        p,choices,_ = sample(seed,0,True)
        label = choices[0]
        perm = PERM[label]
        amt,lim = perturb(seed,p,perm)
        main = render(seed,p,perm,True,hom,True)
        pair = [render(seed,p,perm,True,hom,True,GRID,offset(GRID,v)) for v in (np.zeros(3),amt)]
        # Both paths have identical exposed images, including both endpoint windows.
        np.testing.assert_array_equal(pair[0][[0,-1]],pair[1][[0,-1]])
        z = np.array([[centers(image,np.linalg.inv(hom)) for image in bank] for bank in pair])
        rows.append((seed,p,label,amt,lim,extract(main,hom),z))
        frames.append(np.concatenate([main,*pair]))
    np.savez_compressed(ROOT/f'stress{j}.npz',frames=np.stack(frames),hom=hom,
                        **dict(zip(('seed','params','label','amount','limits','observed','centers'),
                                   map(np.stack,zip(*rows)))))
    print(j,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,range(5),[Path(sys.argv[1]) if len(sys.argv)>1 else None]*5))
