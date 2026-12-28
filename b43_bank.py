"""Anonymous carriers with independent timing, curved excursions and asymmetric bypass."""
from b41_bank import np,Path,setup,images,extract,ProcessPoolExecutor,sys
from b422_bank import fill,P,IDX

ROOT = Path('b43')
N = 80
TRAIN, CAL, TEST = range(20),range(20,28),range(28,60)
TIME = np.arange(-320,821)*.002


def design(j):
    seeds = 48000000+j*100+np.random.default_rng(430000+j).permutation(N)
    keep = np.random.default_rng(4300000+j).permutation(N)<72
    return seeds,keep


def path(times,p,perm):
    a,b,v,w,lane,warp,skew,offset,k = p[:9]
    t = np.asarray(times)[:,None]
    u = t.clip(0,1)
    envelope = np.sin(np.pi*u)**2
    r = u+warp*envelope
    if k[0]==0:
        f = r*r*(3-2*r)
        excursion = envelope
    elif k[0]==1:
        f = r-np.sin(2*np.pi*r)/(2*np.pi)
        excursion = 16*(u*(1-u))**2*(.7+.6*u)
    elif k[0]==3:
        mix = p[9]
        f = r-(1-mix)*np.sin(2*np.pi*r)/(2*np.pi)-mix*np.sin(4*np.pi*r)/(4*np.pi)
        excursion = envelope*(.8+.4*u)
    else:
        # Two acceleration bursts with a dip in forward speed around mid-crossing.
        f = r-np.sin(4*np.pi*r)/(4*np.pi)
        excursion = envelope*(1.4-.8*u)
    j = perm.argsort()
    x = a+(b[j]-a)*f+u*(1-u)*((1-u)*v-u*w[j])+offset*excursion
    if len(p)>9 and k[0]!=3:
        x += p[9]*np.sin(2*np.pi*u)*envelope
    x += t.clip(max=0)*v+(t-1).clip(min=0)*w[j]
    y = .59*(t-.5)+lane*np.sin(np.pi*(u+skew*envelope))**2
    return np.stack([x,y],-1)


def sample(seed,kind,hard=False):
    rng = np.random.default_rng(seed)
    label = np.random.default_rng(seed+500000).integers(6)
    perm = P[label]
    for attempt in range(3000):
        a,b = np.arange(-1,2)*.31+rng.uniform(-.035,.035,(2,3))
        v,w = rng.normal(0,.085,(2,3))
        v += rng.uniform(-.28,.38)*(b[perm.argsort()]-a)
        w += rng.uniform(-.28,.38)*(b-a[perm])
        lane = rng.permutation([-1,0,1])*rng.uniform(.145,.157)+rng.uniform(-.008,.008,3)
        warp = rng.uniform(-.125,.125,3)
        skew = rng.uniform(-.075,.075,3)
        offset = rng.uniform(-.115,.115,3)
        p = np.stack([a,b,v,w,lane,warp,skew,offset,np.full(3,kind)])
        if kind==3:
            p = np.vstack([p,rng.uniform(.05,.95,3)])
        if hard:
            p = np.vstack([p,rng.uniform(-.16,.16,3)])
        z = path(TIME,p,perm)
        d = np.linalg.norm(z-np.roll(z,1,axis=1),axis=-1).min()
        if d<=.12 or abs(z[...,0]).max()>.72:
            continue
        vel = np.diff(z,axis=0)/.002
        speed = np.linalg.norm(vel,axis=-1).max()
        acc = np.linalg.norm(np.diff(vel,axis=0)/.002,axis=-1).max()
        if speed<2.6 and acc<21 and vel[...,1].min()>0:
            return p,label,[d,speed,acc,vel[...,1].min()],attempt
    raise ValueError((seed,kind))


def build(j):
    with np.load(ROOT/('follow_design.npz' if j>=88 else 'design.npz')) as f:
        seeds,keep,hom = f['seed'][j],f['common'][j],f['hom']
    kind = (0 if j<76 else 1) if j>=60 else (0 if j<28 else 1+(j>=44))
    if j>=88:
        kind = 1+(j-88)//12
    rows = []
    for seed in seeds:
        p,label,bounds,attempt = sample(seed,kind,60<=j<88)
        h,poly = setup(seed,3,True,hom)
        frames,drift,width = images(seed,p,P[label],h,poly,True,path,locked=True)
        frames = frames[IDX]
        c,valid = extract(frames,h,3)
        rows.append((seed,label,p,bounds,attempt,h,len(poly),np.resize(poly,(24,2)),drift,width[IDX],
                     c,valid,frames,fill(c,frames,h)))
    keys = 'seed truth params bounds attempt hom vertices poly drift width centers valid frames restored'.split()
    np.savez_compressed(ROOT/f'run{j:02d}.npz',common=keep,**dict(zip(keys,map(np.stack,zip(*rows)))))
    if j%4==3:
        print(j,flush=True)


if __name__=='__main__':
    if '--follow' in sys.argv:
        with np.load(ROOT/'design.npz') as f:
            hom = f['hom']
        seeds,masks = map(np.stack,zip(*(design(j) for j in range(124))))
        np.savez_compressed(ROOT/'follow_design.npz',seed=seeds,common=masks,hom=hom)
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(build,range(88,124)))
        sys.exit()
    test = '--test' in sys.argv
    if '--extra' in sys.argv:
        with np.load(ROOT/('follow_design.npz' if j>=88 else 'design.npz')) as f:
            hom = f['hom']
        seeds,masks = map(np.stack,zip(*(design(j) for j in range(88))))
        np.savez_compressed(ROOT/'design.npz',seed=seeds,common=masks,hom=hom)
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(build,range(60,76)))
        sys.exit()
    if not test:
        with np.load('b42/design.npz') as f:
            hom = f['hom']
        seeds,masks = map(np.stack,zip(*(design(j) for j in range(60))))
        np.savez_compressed(ROOT/'design.npz',seed=seeds,common=masks,hom=hom)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,[j for j in [*TEST,*range(76,88)] if not (ROOT/f'run{j:02d}.npz').exists()] if test else [*TRAIN,*CAL]))
