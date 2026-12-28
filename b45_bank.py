"""Counterfactual finite-shutter renderer. Each tick sees at most one potential event."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from b41_bank import W, H, cv2, setup, extract
from b422_bank import fill
from b45_grid import ROOT, TIMES, P, SPLITS, file, indices

FIELDS = ('dx','x0','h','v','p','q','t0','t1','duration','alpha','feint','first','sign0','sign1')


def motion(seed,domain):
    rng = np.random.default_rng([seed,4504])
    dx = rng.uniform(.275,.305)
    x0 = rng.uniform(-.02,.02)
    h = rng.uniform(.0625,.0645)
    v = rng.uniform(.60,.64)
    p = rng.uniform(-.23,.23)
    delay,independent = rng.uniform(-.045,.045),rng.uniform(-.23,.23)
    q = p+delay if domain=='B' else independent if domain=='D' else p
    t0,t1 = .7+q+np.array([-1,1])*.14/v
    duration = rng.uniform(.35,.365)
    alpha = rng.uniform(.22,.55) if domain in ('A','B','C','D') else 0.
    feint = rng.uniform(.32,.46) if domain in ('C','D') else 0.
    return np.array([dx,x0,h,v,p,q,t0,t1,duration,alpha,feint,
                     rng.integers(2),*rng.choice([-1,1],2)])


def order(a,mode):
    perm = np.arange(3)
    i = int(a[11])
    for k,edge in enumerate((i,1-i)):
        if (mode>>k)&1:
            perm[[edge,edge+1]] = perm[[edge+1,edge]]
    return np.where((P==perm).all(1))[0].item()


def points(a,times,exchange):
    """Canonical slots. exchange determines just the current potential transition."""
    dx,x0,h,v,p,_,t0,t1,tau,alpha,feint,first,s0,s1 = a
    times = np.asarray(times)
    xy = np.empty((*times.shape,3,2))
    xy[...,0] = x0+np.arange(-1,2)*dx
    xy[...,1] = v*(times[...,None]-.7-p)
    for i,c,sign in [(int(first),t0,s0),(1-int(first),t1,s1)]:
        u = ((times-c)/tau+.5).clip(0,1)
        g = 16*(u*(1-u))**2
        f = (1-alpha)*u**3*(10-15*u+6*u**2)+alpha*u*u*(3-2*u)
        slide = np.where((u>0)&(u<1),f,0.) if exchange else .5*feint*g
        xy[...,i:i+2,0] += (dx*slide)[...,None]*np.array([1,-1])
        if exchange:
            xy[...,i:i+2,1] += (sign*h*g)[...,None]*np.array([1,-1])
    return xy


def sensor(seed):
    rng = np.random.default_rng([seed,4505])
    return rng.uniform(-2,2,(2,2)),rng.uniform(.020,.046,len(TIMES))


def render(seed,xyz,ids,drift,hom,poly):
    """A shared sensor field per tick, draw and view, independent of occupancy and bits."""
    corners = xyz[...,None,:]+poly
    frames = np.zeros((len(ids),2,H,W),np.uint8)
    for j,view in enumerate(hom):
        uv = cv2.perspectiveTransform(corners.reshape(-1,1,2),view).reshape(corners.shape)
        uv += ((TIMES[ids]+.2)/1.8)[:,None,None,None,None]*drift[j]
        for k,shutter in enumerate(uv):
            layers = np.zeros((3,H,W),np.uint8)
            for layer,polygons in zip(layers,np.rint(16*shutter).astype('i')):
                for polygon in polygons:
                    cv2.fillConvexPoly(layer,polygon,150,shift=4)
            image = cv2.add(cv2.addWeighted(layers[0],1/3,layers[1],1/3,0),layers[2]//3)
            y,x = np.nonzero(image)
            noise = np.random.default_rng([seed,4506,j,int(ids[k])])
            exposure = noise.uniform(.45,1.55)
            stripe = 165*np.maximum(0,np.cos(.42*x+.21*y+noise.uniform(0,2*np.pi)))**6
            signal = image[y,x]*(1+stripe/150)*exposure
            frames[k,j,y,x] = (signal+noise.normal(0,12,(H,W))[y,x]).clip(0,255).astype('u1')
    return frames


def carrier(seed,domain,hom):
    a = motion(seed,domain)
    h,poly = setup(seed,3,True,hom)
    drift,width = sensor(seed)
    times = TIMES[:,None]+width[:,None]*np.array([-.5,0,.5])
    hit = np.abs(TIMES[:,None]-a[6:8])<(a[8]+width[:,None])/2
    assert not hit[:10].any() and hit.sum(1).max()<=1
    stage = np.where(hit.any(1),hit.argmax(1),-1).astype('i1')
    extra = np.flatnonzero(stage>=0)
    ids = np.r_[np.arange(len(times)),extra]
    xyz = np.concatenate([points(a,times,False),points(a,times[extra],True)])
    frames = render(seed,xyz,ids,drift,h,poly)
    c,valid = extract(frames,h,3)
    restored = fill(c,frames,h)
    # A table of indices reconstructs each of the four complete, coupled counterfactuals.
    select = np.tile(np.arange(len(times)),(4,1))
    select[:,extra] += ((np.arange(4)[:,None]>>stage[extra])&1)*(
        len(times)+np.arange(len(extra))-extra)
    truth = [order(a,m) for m in range(4)]
    assert len(set(truth))==4
    # Never relabel frames at inference. Deduplicate only in storage.
    return dict(seed=seed,motion=a,hom=h,vertices=len(poly),poly=np.resize(poly,(24,2)),
                drift=drift,width=width,stage=stage,select=select.astype('u1'),truth=truth,
                frames=frames,valid=valid,restored=restored,exact=xyz.mean(1))


def build(task):
    d,j = task
    with np.load(ROOT/'design.npz') as f:
        seeds,keep,hom = f[d+'_seed'][j],f[d+'_keep'][j],f['hom']
    rows = [carrier(int(s),d,hom) for s in seeds]
    flat = ('frames','restored','valid','exact')
    offsets = np.cumsum([0]+[len(row['frames']) for row in rows])
    data = {k:(np.concatenate if k in flat else np.stack)([row[k] for row in rows])
            for k in rows[0]}
    data['select'] = (data['select']+offsets[:-1,None,None]).astype('u2')
    assert offsets[-1]<65536
    dest = file(d,j)
    np.savez_compressed(dest,**data,offsets=offsets,keep=keep,fields=FIELDS)
    return str(dest),offsets[-1],dest.stat().st_size


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domains',nargs='+',choices=list(SPLITS))
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    (ROOT/'bank').mkdir(exist_ok=True)
    tasks = [(d,j) for d in args.domains for j in indices(d)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for report in pool.map(build,tasks):
            print(*report,flush=True)
