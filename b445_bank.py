"""Prospective new mechanisms and independent rechecks of all previous motion families."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import b444_bank as preceding
from b44_bank import ROOT,P,TIMES,TIME,N,limits,optical,novel,motion
from b442_bank import sample as second,path as second_path
from b443_bank import sample as third,path as third_path

OUT = ROOT/'history'
NEW = ('saturation','asymmetric','yaw','harmonic')
TEST = range(128)
ALL = range(256)
SUITES = [('unseen',TEST,NEW)]
for index,(_,_,motions) in enumerate(preceding.SUITES):
    SUITES.append(('old'+str(4-index),range(128+32*index,160+32*index),motions))


def scenario(j):
    for _,ids,families in SUITES:
        if j in ids:
            return families[(j-ids.start)//(len(ids)//4)]
    raise ValueError(j)


def generator(j):
    if j in TEST:
        return sample,path
    return [(preceding.sample,preceding.path),(third,third_path),(second,second_path),
            (novel,motion)][(j-128)//32]


def design(j):
    seeds = 74000000+100*j+np.random.default_rng(445000+j).permutation(N)
    mask = np.random.default_rng(4450000+j).permutation(N)<72
    return seeds,mask


def order(period):
    """Map each stream and time to a source. No index contains future observations."""
    s,t = np.indices((len(TEST),80))
    if period:
        s = (s//32+t//period)%4*32+s%32
    return s


def lock():
    seeds,common = map(np.stack,zip(*(design(j) for j in ALL)))
    with np.load(preceding.OUT/'design.npz') as f:
        hom = f['hom']
    with np.load(OUT/'splits.npz') as f:
        assert all(not np.intersect1d(f[k],seeds).size for k in f.files)
    assert np.unique(seeds).size==seeds.size and (common.sum(1)==72).all()
    np.savez_compressed(OUT/'design.npz',seed=seeds,common=common,hom=hom,times=TIMES,
                        stable=order(0),switch16=order(16),switch1=order(1))


def cubic(t):
    t = t.clip(0,1)
    return t*t*(3-2*t)


def saturation(x,gain,center):
    u = np.tanh(-gain*center)
    v = np.tanh(gain*(1-center))
    return (np.tanh(gain*(x-center))-u)/(v-u)


def path(times,p,perm):
    a,b,v,w,lane,skew,offset,lead = p[:8]
    mode = int(p[8,0])
    gain,center,peak,size,yaw,delay,A,B,C,D = p[9:]
    t = np.asarray(times)[:,None]
    u = t.clip(0,1)
    env = 16*(u*(1-u))**2
    j = perm.argsort()
    if mode==0:
        f = saturation(cubic(u),gain,center)
    else:
        t0 = u+delay*env
        f = cubic(t0)
    x = a+(b[j]-a)*f+u*(1-u)*((1-u)*v-u*w[j])
    x += t.clip(max=0)*v+(t-1).clip(min=0)*w[j]
    x += offset*env*(1+lead*(2*u-1))
    s = u+skew*env
    y = .59*(t-.5)+lane*16*(s*(1-s))**2
    if mode==1:
        back = np.where(u<peak,cubic(u/peak),cubic((1-u)/(1-peak)))
        x += size*back
    if mode==2:
        # A small rotation about the instantaneous centroid, with no change of inter-part distances.
        z = yaw*env
        cx,cy = x.mean(1,keepdims=True),y.mean(1,keepdims=True)
        a0,b0 = x-cx,y-cy
        x = cx+np.cos(z)*a0-np.sin(z)*b0
        y = cy+np.sin(z)*a0+np.cos(z)*b0
    if mode==3:
        h = 2*np.pi*u
        x += env*(A*np.cos(h)+B*np.sin(h)+C*np.cos(2*h)+D*np.sin(2*h))
    return np.stack([x,y],-1)


def sample(seed,name):
    rng = np.random.default_rng(seed)
    y = np.random.default_rng(seed+500000).integers(6)
    perm = P[y]
    mode = NEW.index(name)
    for attempt in range(5000):
        a,b = np.arange(-1,2)*.31+rng.uniform(-.035,.035,(2,3))
        v,w = rng.normal(0,.085,(2,3))
        v += rng.uniform(-.28,.38)*(b[perm.argsort()]-a)
        w += rng.uniform(-.28,.38)*(b-a[perm])
        lane = rng.permutation([-1,0,1])*rng.uniform(.145,.157)+rng.uniform(-.008,.008,3)
        skew = rng.uniform(-.075,.075,3)
        offset = rng.uniform(-.115,.115,3)
        lead = rng.uniform(-.75,.75,3)
        gain = rng.uniform(1.5,3.3,3)
        center = rng.uniform(.23,.77)+rng.uniform(-.075,.075,3)
        peak = np.full(3,rng.uniform(.31,.69))
        size = np.full(3,rng.choice([-1,1])*rng.uniform(.06,.18))
        yaw = np.full(3,rng.choice([-1,1])*rng.uniform(.095,.36))
        delay = rng.uniform(-.12,.12)+rng.uniform(-.075,.075,3)
        coeff = rng.uniform(-1,1,(4,3))*np.array([.06,.06,.027,.027])[:,None]
        p = np.stack([a,b,v,w,lane,skew,offset,lead,np.full(3,mode),gain,center,
                      peak,size,yaw,delay,*coeff])
        z = path(TIME,p,perm)
        if abs(z[...,0]).max()>.72:
            continue
        bnd = limits(z)
        d,speed,acc,forward = bnd
        if d>.12 and speed<2.6 and acc<21 and forward>0:
            return p,y,bnd,attempt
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
    cli.add_argument('phase',choices=['lock','render'])
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--overwrite',action='store_true')
    a = cli.parse_args()
    if a.phase=='lock':
        lock()
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(build,[j for j in ALL if a.overwrite or not file(j).exists()]))
