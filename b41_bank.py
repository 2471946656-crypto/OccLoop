"""B41. V003 planar cameras, synthetic shutter integration, blind centroid extraction."""
from b31_scene import cameras, cv2, np, Path, W, H, permutations, ProcessPoolExecutor, sys

ROOT = Path('b41')
RUNS = 16
DOMAINS = dict(disc=(3,False,False), disc_noise=(3,False,True),
               shifted=(3,True,False), combined=(3,True,True),
               two=(2,True,True), four=(4,True,True))
PERMS = {n:np.array(list(permutations(range(n)))) for n in (2,3,4)}
VIDEO = [*np.arange(-6,-1)/10,*np.arange(12,17)/10,3/8]


def release(n,j):
    m = 80 if n==3 else 20
    return np.random.default_rng(4100000+n*1000+j).permutation(m)<9*m//10


def path(times,p,perm):
    x0,x1,v0,v1,lane,warp = p
    t = np.asarray(times)[:,None]
    u = t.clip(0,1)
    r = u+warp*np.sin(np.pi*u)**2
    f = r-np.sin(2*np.pi*r)/(2*np.pi)
    j = perm.argsort()
    x = (1-f)*x0+f*x1[j]+u*(1-u)*((1-u)*v0-u*v1[j])
    x += t.clip(max=0)*v0+(t-1).clip(min=0)*v1[j]
    y = .59*(t-.5)+lane*np.sin(np.pi*u)**2
    return np.stack([x,y],-1)


def scene(seed,n):
    rng = np.random.default_rng(seed)
    label = np.random.default_rng(seed+500000).integers(len(PERMS[n]))
    perm = PERMS[n][label]
    slots = np.arange(n)-(n-1)/2
    ii,jj = np.triu_indices(n,1)
    for _ in range(1500):
        a,b = slots*(.29 if n==4 else .31)+rng.uniform(-.035,.035,(2,n))
        v,w = rng.normal(0,.075,(2,n))
        v += rng.uniform(-.18,.36)*(b[perm.argsort()]-a)
        w += rng.uniform(-.18,.36)*(b-a[perm])
        lane = rng.permutation(slots)*(.114 if n==4 else .158)
        p = np.stack([a,b,v,w,lane,np.full(n,rng.uniform(-.085,.085))])
        z = path(np.arange(-320,821)*.002,p,perm)
        d = np.linalg.norm(z[:,ii]-z[:,jj],axis=-1).min()
        if d < (.096 if n==4 else .12) or abs(z[...,0]).max()>.72:
            continue
        vel = np.diff(z,axis=0)/.002
        speed = np.linalg.norm(vel,axis=-1).max()
        acc = np.linalg.norm(np.diff(vel,axis=0)/.002,axis=-1).max()
        if speed<2.5 and acc<18:
            return p,label,np.array([d,speed,acc,vel[...,1].min()])
    raise ValueError((seed,n))


def setup(seed,n,shift,hom):
    rng = np.random.default_rng(seed+1000000)
    angle = np.arange(24)*np.pi/12
    poly = np.stack([np.cos(angle),np.sin(angle)],1)
    if not shift:
        return hom,poly*.057
    radius = rng.uniform(.036,.044) if n==4 else rng.uniform(.039,.057)
    if rng.random()<.5:
        poly = np.array([[1,1],[-1,1],[-1,-1],[1,-1]])/np.sqrt(1+.72**2)
    poly[:,1] *= .72
    a = rng.uniform(-np.pi,np.pi)
    poly = radius*poly@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    views = []
    for h,sign in zip(hom,[-1,1]):
        a = sign*rng.uniform(.12,.36)
        c,s = np.cos(a),np.sin(a)
        dx,dy = rng.uniform(-.04,.04,2)
        zoom = rng.uniform(.88,1.06)
        views.append(np.array([[zoom,0,(1-zoom)*79.5],[0,zoom,(1-zoom)*59.5],[0,0,1]])
                     @h@np.array([[c,-s,dx],[s,c,dy],[0,0,1]]))
    return np.array(views),poly


def images(seed,p,perm,h,poly,noisy,trajectory=path,locked=False):
    rng = np.random.default_rng(seed+2000000)
    repeats = 4 if noisy else 1
    times = np.r_[VIDEO,np.tile([5/8,6/8],repeats)]
    drift = rng.uniform(-2,2,(2,2)) if noisy else np.zeros((2,2))
    width = rng.uniform(.02,.066,len(times)) if noisy else np.zeros(len(times))
    sample = times[:,None]+width[:,None]*(np.array([-.5,0,.5]) if noisy else np.array([0.]))
    xyz = trajectory(sample.ravel(),p,perm).reshape(*sample.shape,len(perm),2)
    corners = xyz[...,None,:]+poly
    frames = np.zeros((len(times),2,H,W),np.uint8)
    for j,view in enumerate(h):
        uv = cv2.perspectiveTransform(corners.reshape(-1,1,2),view).reshape(corners.shape)
        uv += ((times+.6)/2.2)[:,None,None,None,None]*drift[j]
        for k,(frame,shutter) in enumerate(zip(frames[:,j],uv)):
            layers = np.zeros((len(shutter),H,W),np.uint8)
            for layer,polygons in zip(layers,np.rint(16*shutter).astype('i')):
                for polygon in polygons:
                    cv2.fillConvexPoly(layer,polygon,150,shift=4)
            if not noisy:
                frame[:] = layers[0]
                continue
            # Pixel intensities are integrated over three shutter samples.
            image = cv2.add(cv2.addWeighted(layers[0],1/3,layers[1],1/3,0),layers[2]//3)
            y,x = np.nonzero(image)
            if locked:
                rng = np.random.default_rng([int(seed),420,j,k])
            exposure = rng.uniform(.45,1.55)
            stripe = 165*np.maximum(0,np.cos(.42*x+.21*y+rng.uniform(0,2*np.pi)))**6
            signal = image[y,x]*(1+stripe/150)*exposure
            noise = rng.normal(0,12,(H,W))[y,x] if locked else rng.normal(0,12,len(y))
            frame[y,x] = (signal+noise).clip(0,255).astype('u1')
    return frames,drift,width


def extract(frames,h,n):
    inv = np.linalg.inv(h)
    centers = np.full((len(frames),n,2),np.nan)
    views = np.zeros((len(frames),2),bool)
    for k,pair in enumerate(frames):
        points = []
        for j,frame in enumerate(pair):
            _,_,stats,xy = cv2.connectedComponentsWithStats(cv2.threshold(frame,54,255,cv2.THRESH_BINARY)[1])
            cand = xy[1:][stats[1:,4]>=5]
            if len(cand)==n:
                views[k,j] = True
                points.append(cv2.perspectiveTransform(cand[:,None],inv[j])[:,0])
        if not points:
            continue
        a = points[0]
        if len(points)==2:
            b = points[1][PERMS[n]]
            a = (a+b[((a-b)**2).sum((1,2)).argmin()])/2
        centers[k] = a[a[:,0].argsort()]
    return centers,views


def build(args):
    domain,j,hom = args
    n,shift,noisy = DOMAINS[domain]
    keep = release(n,j)
    rows = []
    for i in range(len(keep)):
        seed = 41000000+n*100000+j*100+i
        p,label,bounds = scene(seed,n)
        h,poly = setup(seed,n,shift,hom)
        frames,drift,width = images(seed,p,PERMS[n][label],h,poly,noisy)
        x,ok = extract(frames,h,n)
        rows.append((seed,label,p,bounds,h,len(poly),np.resize(poly,(24,2)),drift,width,x,ok,frames))
    keys = 'seed truth params bounds hom vertices poly drift width centers valid frames'.split()
    np.savez_compressed(ROOT/f'{domain}_{j:02d}.npz',common=keep,**dict(zip(keys,map(np.stack,zip(*rows)))))
    if j%4==3:
        print(domain,j,flush=True)


if __name__=='__main__':
    hom = cameras(Path(sys.argv[1]))
    np.savez_compressed(ROOT/'release.npz',hom=hom,**{str(n):np.stack([release(n,j) for j in range(RUNS)]) for n in PERMS})
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,[(d,j,hom) for d in DOMAINS for j in range(RUNS)]))
