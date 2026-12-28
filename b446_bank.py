"""One supplemental sealed dual-view test after the B44.5 study."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import b445_bank as older
from b44_bank import ROOT,P,TIMES,TIME,N,limits,optical,cubic

OUT = ROOT/'axis'
NEW = ('field','spread','fork','relay')
TEST = range(96)
CHECK = range(96,128)
ALL = range(128)
SUITES = [('new',TEST,NEW),('repeat',CHECK,older.NEW)]


def scenario(j):
    for tag,ids,names in SUITES:
        if j in ids:
            return names[(j-ids.start)//(len(ids)//4)]
    raise ValueError(j)


def generator(j):
    return (sample,path) if j in TEST else (older.sample,older.path)


def design(j):
    seeds = 78000000+100*j+np.random.default_rng(446000+j).permutation(N)
    mask = np.random.default_rng(4460000+j).permutation(N)<72
    return seeds,mask


def rotation():
    s,t = np.indices((len(TEST),N))
    return ((s//24+t)%4)*24+s%24


def lock():
    seeds,common = map(np.stack,zip(*(design(j) for j in ALL)))
    with np.load(older.OUT/'design.npz') as f:
        hom = f['hom']
    with np.load(OUT/'splits.npz') as f:
        assert all(not np.intersect1d(f[k],seeds).size for k in f.files)
    assert np.unique(seeds).size==seeds.size and (common.sum(1)==72).all()
    np.savez_compressed(OUT/'design.npz',seed=seeds,common=common,hom=hom,times=TIMES,
                        switched=rotation())


def handoff(t,ratio,center,width):
    # Integrate a logistic change in actuator rate and normalize the travelled distance.
    def integral(u):
        return u+(ratio-1)*width*(np.logaddexp(0,(u-center)/width)-np.logaddexp(0,-center/width))
    return integral(t)/integral(1.)


def path(times,p,perm):
    a,b,v,w,lane,skew,offset,lead = p[:8]
    mode = int(p[8,0])
    freq,phase,force,elastic,asym,peak,angle,ratio,center,width,delay = p[9:]
    t = np.asarray(times)[:,None]
    u = t.clip(0,1)
    env = 16*(u*(1-u))**2
    j = perm.argsort()
    progress = handoff(u,ratio,center,width) if mode==3 else u+delay*env
    x = a+(b[j]-a)*cubic(progress)+u*(1-u)*((1-u)*v-u*w[j])
    x += t.clip(max=0)*v+(t-1).clip(min=0)*w[j]
    x += offset*env*(1+lead*(2*u-1))
    s = u+skew*env
    lateral = lane*16*(s*(1-s))**2
    if mode==0:
        # A common displacement field sampled at different instantaneous positions.
        x = x+env*force*np.sin(freq*x+phase)
    elif mode==1:
        centroid = x.mean(1,keepdims=True)
        x = centroid+(x-centroid)*(1+elastic*env*(1+asym*(2*u-1)))
    elif mode==2:
        # The two sides of the fork have different inclination.
        stage = np.where(u<peak,u/peak,(1-u)/(1-peak))
        lateral = lane*cubic(stage)
        x = x+lateral*angle*np.tanh(5*(peak-u))
    y = .59*(t-.5)+lateral
    return np.stack([x,y],-1)


def sample(seed,name):
    rng = np.random.default_rng(seed)
    label = np.random.default_rng(seed+500000).integers(6)
    perm = P[label]
    mode = NEW.index(name)
    def shared(lo,hi):
        return np.full(3,rng.uniform(lo,hi))
    for attempt in range(5000):
        a,b = np.arange(-1,2)*.31+rng.uniform(-.035,.035,(2,3))
        v,w = rng.normal(0,.085,(2,3))
        v += rng.uniform(-.28,.38)*(b[perm.argsort()]-a)
        w += rng.uniform(-.28,.38)*(b-a[perm])
        lane = rng.permutation([-1,0,1])*rng.uniform(.145,.157)+rng.uniform(-.008,.008,3)
        skew = rng.uniform(-.075,.075,3)
        offset = rng.uniform(-.115,.115,3)
        lead = rng.uniform(-.75,.75,3)
        freq,phase,force = shared(3,8),shared(-np.pi,np.pi),shared(.055,.165)
        elastic = shared(.25,.65)*rng.choice([-1,1])
        asym = shared(-.75,.75)
        peak = shared(.44,.56)+rng.uniform(-.032,.032,3)
        angle = shared(.44,1.16)*rng.choice([-1,1])+rng.normal(0,.085,3)
        ratio = np.exp(rng.uniform(-1.9,1.9,3))
        center = shared(.25,.75)+rng.uniform(-.065,.065,3)
        width = rng.uniform(.028,.11,3)
        delay = rng.uniform(-.09,.09)+rng.uniform(-.09,.09,3)
        p = np.stack([a,b,v,w,lane,skew,offset,lead,np.full(3,mode),freq,phase,force,elastic,
                      asym,peak,angle,ratio,center,width,delay])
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
    cli.add_argument('phase',choices=['lock','render','stress'])
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--overwrite',action='store_true')
    a = cli.parse_args()
    if a.phase=='lock':
        lock()
    elif a.phase=='stress':
        # Feasibility only. No camera, inference or access to any future test seed.
        for name in NEW:
            attempts = [sample(83000000+i,name)[-1] for i in range(200)]
            print(name,np.mean(attempts),max(attempts))
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(build,[j for j in ALL if a.overwrite or not file(j).exists()]))
