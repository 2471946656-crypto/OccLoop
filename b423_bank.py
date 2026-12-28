"""Fresh B37 type motion with the frozen B41 optical front end."""
from b422_bank import (ROOT, np, setup, images, extract, P, IDX, fill, ProcessPoolExecutor)
from b35_bank import triple,profile
from b31_scene import motion

IDS = range(168,192)


def release(j):
    return np.random.default_rng(423000+j).permutation(160)<144


def trajectory(t,p,perm):
    params,a,kind = p
    z = motion(t,params,perm)
    z[:,:,0] += profile(t,kind)[:,None]*a
    return z


def build(j):
    kind = (900000,1000000)[(j//2)%2]
    time = np.arange(-300,801)*.002
    drift = np.r_[np.zeros(20),np.arange(1,41)/41,np.ones(20)]
    if j%2:
        drift = 1-drift
    with np.load(ROOT/'design.npz') as f:
        hom = f['hom']
    rows = []
    for i,mix in enumerate(np.r_[np.zeros(40),np.ones(40),drift]):
        seed = 8000000+j*100000+i
        for attempt in range(6):
            source,y,decoy,params,a,_ = triple(seed+attempt*160,kind)
            p = (1-mix)*params[1]+mix*params[2]
            z = trajectory(time,(p,a,kind),P[y])
            d = np.linalg.norm(z-np.roll(z,1,axis=1),axis=-1).min()
            v = np.diff(z,axis=0)/.002
            speed = np.linalg.norm(v,axis=-1).max()
            acc = np.linalg.norm(np.diff(v,axis=0)/.002,axis=-1).max()
            if d>.120 and speed<1.65 and acc<8 and abs(z[:,:,0]).max()<.735:
                break
        else:
            raise ValueError(seed)
        h,poly = setup(seed,3,True,hom)
        frames,offset,width = images(seed,(p,a,kind),P[y],h,poly,True,trajectory)
        frames = frames[IDX]
        c,ok = extract(frames,h,3)
        rows.append((seed,source,y,decoy,mix,p,a,[d,speed,acc],h,len(poly),np.resize(poly,(24,2)),
                     offset,width[IDX],c,ok,frames,fill(c,frames,h)))
    keys = 'seed source truth decoy mix params amplitude bounds hom vertices poly drift width centers valid frames restored'.split()
    np.savez_compressed(ROOT/f'transfer{j}.npz',kind=kind,common=release(j),
                        **dict(zip(keys,map(np.stack,zip(*rows)))))
    print(j,flush=True)


if __name__=='__main__':
    np.savez_compressed(ROOT/'transfer_lists.npz',common=np.stack([release(j) for j in IDS]))
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,IDS))
