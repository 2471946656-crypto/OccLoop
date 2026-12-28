"""Fresh B44.3 generators. No torch or learned classifier is used to select scenes."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from b44_bank import ROOT,N,FAMILIES,P,TIMES,TIME,limits,optical,novel,motion
from b442_bank import NEW as PREVIOUS,sample as sample_prev,path as path_prev
OUT = ROOT/'check'
NEW = ('clock','spline','kick','lane')
TEST = range(96)
RECOVERY = range(96,128)
REPEAT = range(128,160)
ALL = range(160)
SUITES = [('unseen',TEST,NEW),('recovery',RECOVERY,PREVIOUS),('repeat',REPEAT,FAMILIES)]


def scenario(j):
    for _,ids,families in SUITES:
        if j in ids:
            return families[(j-ids.start)//(len(ids)//len(families))]
    raise ValueError(j)


def design(j):
    seeds = 61000000+100*j+np.random.default_rng(443000+j).permutation(N)
    common = np.random.default_rng(4430000+j).permutation(N)<72
    return seeds,common


def lock():
    OUT.mkdir(parents=True,exist_ok=True)
    seeds,common = map(np.stack,zip(*(design(j) for j in ALL)))
    with np.load(ROOT/'joint/design.npz') as f:
        hom = f['hom']
        assert np.intersect1d(f['seed'],seeds).size==0
    with np.load(ROOT/'joint/splits.npz') as f:
        assert all(np.intersect1d(f[k],seeds).size==0 for k in f.files)
    assert seeds.size==len(np.unique(seeds)) and (common.sum(1)==72).all()
    np.savez_compressed(OUT/'design.npz',seed=seeds,common=common,times=TIMES,hom=hom)


def clock(u,tilt):
    left = np.exp(tilt)*u*u
    return left/(left+(1-u)**2)


def hermite(t,a,b,v,w,span):
    return a+(b-a)*(t*t*(3-2*t))+span*t*(1-t)*((1-t)*v-t*w)


def progress(u,p):
    mode = int(p[8,0])
    tilt,early,late,center,radius,amplitude,angle = p[9:16]
    if mode==0:
        return clock(u,tilt)
    if mode==1:
        a,b = late/.70,(1-early)/.70
        return np.where(u<.30,hermite(u/.30,0,early,0,a,.30),
                        np.where(u<.70,hermite((u-.30)/.40,early,late,a,b,.40),
                                 hermite((u-.70)/.30,late,1,b,0,.30)))
    if mode==2:
        local = ((u-center)/radius).clip(-1,1)
        return clock(u,tilt)+amplitude*(1-local**2)**3
    if mode==3:
        return u*u*(3-2*u)+angle*np.sin(np.pi*u)**2
    raise ValueError(mode)


def path(times,p,perm):
    a,b,v,w,lane,skew,offset,lead = p[:8]
    t = np.asarray(times)[:,None]
    u = t.clip(0,1)
    env = 16*(u*(1-u))**2
    j = perm.argsort()
    x = a+(b[j]-a)*progress(u,p)+u*(1-u)*((1-u)*v-u*w[j])
    x += t.clip(max=0)*v+(t-1).clip(min=0)*w[j]
    x += offset*env*(1+lead*(2*u-1))
    s = u+skew*env
    bypass = lane*16*(s*(1-s))**2
    if int(p[8,0])==3:
        x += bypass*(p[16]+p[17]*(2*u-1))
    y = .59*(t-.5)+bypass
    return np.stack([x,y],-1)


def sample(seed,name):
    rng = np.random.default_rng(seed)
    label = np.random.default_rng(seed+500000).integers(6)
    perm = P[label]
    k = NEW.index(name)
    for attempt in range(5000):
        a,b = np.arange(-1,2)*.31+rng.uniform(-.035,.035,(2,3))
        v,w = rng.normal(0,.085,(2,3))
        v += rng.uniform(-.28,.38)*(b[perm.argsort()]-a)
        w += rng.uniform(-.28,.38)*(b-a[perm])
        lane = rng.permutation([-1,0,1])*rng.uniform(.145,.157)+rng.uniform(-.008,.008,3)
        skew = rng.uniform(-.075,.075,3)
        offset = rng.uniform(-.115,.115,3)
        lead = rng.uniform(-.75,.75,3)
        tilt = rng.uniform(-2.15,2.15)+rng.normal(0,.13,3)
        if k==2:
            tilt = rng.uniform(-1.8,1.8,3)
        early = rng.uniform(-.09,.55,3)
        late = rng.uniform(.45,1.09,3)
        center = rng.uniform(.33,.67,3)
        radius = rng.uniform(.215,.315,3)
        amplitude = rng.permutation([-1,0,1])*rng.uniform(.09,.23,3)
        angle = rng.uniform(-.32,.32)+rng.uniform(-.055,.055,3)
        detour = np.full(3,rng.choice([-1,1])*rng.uniform(.38,.86))
        twist = np.full(3,rng.uniform(-.94,.94))
        p = np.stack([a,b,v,w,lane,skew,offset,lead,np.full(3,k),tilt,early,late,
                      center,radius,amplitude,angle,detour,twist])
        z = path(TIME,p,perm)
        if abs(z[...,0]).max()>.72:
            continue
        bounds = limits(z)
        d,speed,acc,forward = bounds
        if d>.12 and speed<2.6 and acc<21 and forward>0:
            return p,label,bounds,attempt
    raise ValueError((int(seed),name))


def file(j):
    return OUT/f'run{j:03d}.npz'


def generator(j):
    if j in TEST:
        return sample,path
    if j in RECOVERY:
        return sample_prev,path_prev
    if j in REPEAT:
        return novel,motion
    raise ValueError(j)


def build(j):
    with np.load(OUT/'design.npz') as f:
        seeds,common,hom = f['seed'][j],f['common'][j],f['hom']
    fn,trajectory = generator(j)
    rows = []
    for seed in seeds:
        p,y,bnd,tried = fn(seed,scenario(j))
        rows.append((seed,y,p,bnd,tried,*optical(seed,p,y,hom,trajectory)))
    fields = 'seed truth params bounds attempt hom vertices poly drift width centers valid frames restored'.split()
    np.savez_compressed(file(j),common=common,**dict(zip(fields,map(np.stack,zip(*rows)))))
    if j%8==7:
        print(scenario(j),j+1,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('phase',choices=['lock','render'])
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--overwrite',action='store_true')
    args = cli.parse_args()
    if args.phase=='lock':
        lock()
    else:
        items = [j for j in ALL if args.overwrite or not file(j).exists()]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(build,items))
