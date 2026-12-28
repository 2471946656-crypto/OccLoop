"""Matched interventions on lateral motion timing with held-out amplitudes."""
from b41_bank import (np, Path, PERMS, setup, images, extract, path, ProcessPoolExecutor, sys)

ROOT = Path('b42')
TRAIN, CAL, TEST = range(16),range(16,22),range(22,54)
COUNT = 80
TIME = np.arange(-320,821)*.002


def release(j):
    return np.random.default_rng(420000+j).permutation(COUNT)<72


def sequence(j,length=4,flip=False):
    return (np.arange(COUNT)//length+j+int(flip))%2


def sample(seed,amplitude):
    rng = np.random.default_rng(seed)
    label = np.random.default_rng(seed+500000).integers(6)
    perm = PERMS[3][label]
    for _ in range(3000):
        a,b = np.arange(-1,2)*.31+rng.uniform(-.035,.035,(2,3))
        v,w = rng.normal(0,.075,(2,3))
        v += rng.uniform(-.18,.36)*(b[perm.argsort()]-a)
        w += rng.uniform(-.18,.36)*(b-a[perm])
        lane = rng.permutation([-1,0,1])*.158
        pair = []
        limits = []
        for direction in (-1,1):
            p = np.stack([a,b,v,w,lane,np.full(3,direction*amplitude)])
            z = path(TIME,p,perm)
            d = np.linalg.norm(z-np.roll(z,1,axis=1),axis=-1).min()
            if d<=.12 or abs(z[...,0]).max()>.72:
                break
            vel = np.diff(z,axis=0)/.002
            speed = np.linalg.norm(vel,axis=-1).max()
            acc = np.linalg.norm(np.diff(vel,axis=0)/.002,axis=-1).max()
            if speed>=2.5 or acc>=18 or vel[...,1].min()<=0:
                break
            pair.append(p)
            limits.append([d,speed,acc,vel[...,1].min()])
        if len(pair)==2:
            return pair,label,limits
    raise ValueError(seed)


def build(j):
    with np.load(ROOT/'design.npz') as design:
        hom = design['hom']
        seeds = design['seeds'][j]
    rows = []
    for seed in seeds:
        params,label,limits = sample(seed,.1 if j in TEST else .075)
        h,poly = setup(seed,3,True,hom)
        sets = []
        for p in params:
            frames,drift,width = images(seed,p,PERMS[3][label],h,poly,True)
            x,ok = extract(frames,h,3)
            sets.append((x,ok,frames))
        rows.append((seed,label,params,limits,h,len(poly),np.resize(poly,(24,2)),
                     drift,width,*map(np.stack,zip(*sets))))
    keys = 'seed truth params bounds hom vertices poly drift width centers valid frames'.split()
    np.savez_compressed(ROOT/f'run{j:02d}.npz',common=release(j),**dict(zip(keys,map(np.stack,zip(*rows)))))
    print(j,flush=True)


if __name__=='__main__':
    ids = list(TEST if '--test' in sys.argv else (*TRAIN,*CAL))
    if '--test' not in sys.argv:
        with np.load('b41/release.npz') as f:
            hom = f['hom']
        seeds = np.stack([42000000+100*j+np.random.default_rng(4200000+j).permutation(COUNT)
                          for j in range(TEST.stop)])
        np.savez_compressed(ROOT/'design.npz',hom=hom,seeds=seeds,common=np.stack([release(j) for j in range(TEST.stop)]))
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,ids))
