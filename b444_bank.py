"""B44.4 sealed multi-physics reranking trials with no disclosure of the motion family."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from b44_bank import ROOT,N,FAMILIES,P,TIMES,TIME,limits,optical,novel,motion
from b442_bank import NEW as EARLY,sample as sample_early,path as path_early
from b443_bank import NEW as LATE,sample as sample_late,path as path_late

OUT = ROOT/'mixture'
NEW = ('pulses','vibration','slip','flex')
TEST = range(96)
CHECK = range(96,128)
RECOVERY = range(128,160)
REPEAT = range(160,192)
ALL = range(192)
SUITES = [('unseen',TEST,NEW),('check',CHECK,LATE),('recovery',RECOVERY,EARLY),('repeat',REPEAT,FAMILIES)]


def scenario(j):
    for _,ids,families in SUITES:
        if j in ids:
            return families[(j-ids.start)//(len(ids)//4)]
    raise ValueError(j)


def design(j):
    seeds = 68000000+100*j+np.random.default_rng(444000+j).permutation(N)
    common = np.random.default_rng(4440000+j).permutation(N)<72
    return seeds,common


def lock():
    OUT.mkdir(parents=True,exist_ok=True)
    seeds,common = map(np.stack,zip(*(design(j) for j in ALL)))
    with np.load(ROOT/'check/design.npz') as f:
        hom = f['hom']
    with np.load(OUT/'splits.npz') as f:
        assert all(np.intersect1d(f[k],seeds).size==0 for k in f.files)
    assert seeds.size==len(np.unique(seeds)) and (common.sum(1)==72).all()
    np.savez_compressed(OUT/'design.npz',seed=seeds,common=common,times=TIMES,hom=hom)


def pulse(u):
    v = u.clip(0.,1.)
    return v-np.sin(2*np.pi*v)/(2*np.pi)


def progress(u,p):
    k = int(p[8,0])
    split,end,start,phase,amount,early = p[9:15]
    if k==0:
        return split*pulse(u/end)+(1-split)*pulse((u-start)/(1-start))
    if k==1:
        return u*u*(3-2*u)+amount*np.sin(np.pi*u)**2*np.sin(4*np.pi*u+phase)
    if k==2:
        return pulse(u+early*np.sin(np.pi*u)**2)
    if k==3:
        return .5*(pulse(u)+u*u*(3-2*u))+early*16*(u*(1-u))**2
    raise ValueError(k)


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
    if int(p[8,0])==2:
        # Unobserved lateral excursion of the entire set of carriers.
        x += p[15]*np.sin(np.pi*u)**2*(1+p[16]*np.sin(2*np.pi*u))
    if int(p[8,0])==3:
        # Individual gains, a curved relation to the longitudinal offset, oscillatory twist.
        bypass = lane*np.sin(np.pi*s)**2
        x += bypass*(p[17]+p[18]*bypass+p[19]*np.cos(np.pi*u))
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
        split = rng.uniform(.12,.88,3)
        end = rng.uniform(.54,.83,3)
        start = rng.uniform(.17,.46,3)
        phase = rng.uniform(0,2*np.pi,3)
        amount = rng.uniform(.035,.15,3)
        early = rng.uniform(-.19,.19)+rng.uniform(-.055,.055,3)
        slip = np.full(3,rng.choice([-1,1])*rng.uniform(.055,.155))
        wave = np.full(3,rng.uniform(-.59,.59))
        gain = rng.choice([-1,1])*rng.uniform(.22,.76)+rng.uniform(-.25,.25,3)
        curve = np.full(3,rng.uniform(-2.1,2.1))
        twist = np.full(3,rng.uniform(-.83,.83))
        p = np.stack([a,b,v,w,lane,skew,offset,lead,np.full(3,k),split,end,start,phase,amount,early,
                      slip,wave,gain,curve,twist])
        z = path(TIME,p,perm)
        if abs(z[...,0]).max()>.72:
            continue
        bnd = limits(z)
        d,speed,acc,forward = bnd
        if d>.12 and speed<2.6 and acc<21 and forward>0:
            return p,label,bnd,attempt
    raise ValueError((int(seed),name))


def file(j):
    return OUT/f'run{j:03d}.npz'


def generator(j):
    if j in TEST:
        return sample,path
    if j in CHECK:
        return sample_late,path_late
    if j in RECOVERY:
        return sample_early,path_early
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
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--overwrite',action='store_true')
    args = cli.parse_args()
    if args.phase=='lock':
        lock()
    else:
        items = [j for j in ALL if args.overwrite or not file(j).exists()]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(build,items))
