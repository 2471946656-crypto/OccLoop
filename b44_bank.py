"""B44 locked dual-camera banks. The scoring code never reads motion parameters."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from b43_bank import sample as known, path as known_path, setup, images, extract, fill, IDX, P

ROOT = Path('b44')
N = 80
HARD = range(12)
CAL = range(12,36)
TEST = range(36,116)
FAMILIES = ('ramp','dwell','rebound','mixed')
TIME = np.arange(-320,821)*.002
TIMES = np.r_[np.arange(-6,-1)/10,np.arange(12,17)/10,3/8,np.full(4,5/8)]


def design(j):
    rng = np.random.default_rng(440000+j)
    seeds = 54000000+100*j+rng.permutation(N)
    common = np.random.default_rng(4400000+j).permutation(N)<72
    return seeds,common


def scenario(j):
    if j in HARD:
        return 'reverse'
    if j in CAL:
        return ('reverse','cycloid','slow','blend')[(j-12)%4]
    if j in TEST:
        return FAMILIES[(j-36)//20]
    raise ValueError(j)


def cubic(t):
    t = t.clip(0,1)
    return t*t*(3-2*t)


def progress(t,pars):
    kind,rise,fall,mid,duration,portion,damping,amount = pars
    # A trapezoidal speed profile with independent acceleration and braking times.
    ramp = (.5*(np.minimum(t,rise)**2)/rise + (t-rise).clip(min=0)
            - .5*(t-1+fall).clip(min=0)**2/fall)/(1-.5*(rise+fall))
    # A finite stop, with the two ramps spanning different distances.
    stop,start = mid-.5*duration,mid+.5*duration
    dwell = portion*cubic(t/stop)+(1-portion)*cubic((t-start)/(1-start))
    # Underdamped step over one oscillation, normalized to the observed endpoint.
    freq = 2*np.pi
    elastic = (1-np.exp(-damping*t)*(np.cos(freq*t)
              +(damping/freq)*np.sin(freq*t)))/(1-np.exp(-damping))
    rebound = amount*elastic+(1-amount)*cubic(t)
    return np.where(kind==0,ramp,np.where(kind==1,dwell,rebound))


def motion(times,p,perm):
    a,b,v,w,lane,skew,offset,lead = p[:8]
    t = np.asarray(times)[:,None]
    u = t.clip(0,1)
    envelope = 16*(u*(1-u))**2
    f = progress(u,p[8:])
    j = perm.argsort()
    x = a+(b[j]-a)*f+u*(1-u)*((1-u)*v-u*w[j])
    x += t.clip(max=0)*v+(t-1).clip(min=0)*w[j]
    x += offset*envelope*(1+lead*(2*u-1))
    s = u+skew*envelope
    y = .59*(t-.5)+lane*16*(s*(1-s))**2
    return np.stack([x,y],-1)


def limits(z):
    dt = .002
    d = np.linalg.norm(z-np.roll(z,1,axis=1),axis=2).min()
    vel = np.diff(z,axis=0)/dt
    speed = np.linalg.norm(vel,axis=2).max()
    acc = np.linalg.norm(np.diff(vel,axis=0)/dt,axis=2).max()
    return np.array([d,speed,acc,vel[...,1].min()])


def novel(seed,name):
    rng = np.random.default_rng(seed)
    y = np.random.default_rng(seed+500000).integers(6)
    perm = P[y]
    kind = FAMILIES.index(name)
    modes = rng.permutation(3) if kind==3 else np.full(3,kind)
    for attempt in range(5000):
        a,b = np.arange(-1,2)*.31+rng.uniform(-.035,.035,(2,3))
        v,w = rng.normal(0,.085,(2,3))
        v += rng.uniform(-.28,.38)*(b[perm.argsort()]-a)
        w += rng.uniform(-.28,.38)*(b-a[perm])
        lane = rng.permutation([-1,0,1])*rng.uniform(.145,.157)+rng.uniform(-.008,.008,3)
        p = np.stack([a,b,v,w,lane,rng.uniform(-.075,.075,3),rng.uniform(-.115,.115,3),
                      rng.uniform(-.75,.75,3),modes,rng.uniform(.12,.36,3),rng.uniform(.12,.36,3),
                      rng.uniform(.43,.57,3),rng.uniform(.06,.23,3),rng.uniform(.32,.68,3),
                      rng.uniform(1.5,3.8,3),rng.uniform(.22,.63,3)])
        z = motion(TIME,p,perm)
        if abs(z[...,0]).max()>.72:
            continue
        d,speed,acc,forward = limits(z)
        if d>.12 and speed<2.6 and acc<21 and forward>0:
            return p,y,np.array([d,speed,acc,forward]),attempt
    raise ValueError((int(seed),name))


def optical(seed,p,y,h0,trajectory):
    h,poly = setup(seed,3,True,h0)
    frames,drift,width = images(seed,p,P[y],h,poly,True,trajectory,locked=True)
    # Only the mandated frames are retained or ever passed to perception.
    frames = frames[IDX]
    c,valid = extract(frames,h,3)
    return (h,len(poly),np.resize(poly,(24,2)),drift,width[IDX],c,valid,frames,fill(c,frames,h))


def build(j):
    with np.load(ROOT/'design.npz') as f:
        seeds,keep,hom = f['seed'][j],f['common'][j],f['hom']
    name = scenario(j)
    rows = []
    for seed in seeds:
        if j in TEST:
            p,y,bounds,attempt = novel(seed,name)
            trajectory = motion
        else:
            kind = dict(reverse=0,cycloid=1,slow=2,blend=3)[name]
            p,y,bounds,attempt = known(seed,kind,name=='reverse')
            trajectory = known_path
        rows.append((seed,y,p,bounds,attempt,*optical(seed,p,y,hom,trajectory)))
    keys = 'seed truth params bounds attempt hom vertices poly drift width centers valid frames restored'.split()
    np.savez_compressed(ROOT/f'run{j:03d}.npz',common=keep,**dict(zip(keys,map(np.stack,zip(*rows)))))
    if j%4==3:
        print(j,flush=True)


def lock():
    seeds,keep = map(np.stack,zip(*(design(j) for j in range(TEST.stop))))
    with np.load('b43/design.npz') as f:
        hom = f['hom']
    np.savez_compressed(ROOT/'design.npz',hom=hom,seed=seeds,common=keep)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('phase',choices=['dev','test'])
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--overwrite',action='store_true')
    args = cli.parse_args()
    if args.phase=='dev':
        lock()
    ids = TEST if args.phase=='test' else [*HARD,*CAL]
    todo = [j for j in ids if args.overwrite or not (ROOT/f'run{j:03d}.npz').exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(build,todo))
