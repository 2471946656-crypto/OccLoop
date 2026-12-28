"""Blind instance recovery and independent one-version-only B42.2 streams."""
from b42_bank import ROOT,np,setup,images,extract,PERMS,COUNT,sample,ProcessPoolExecutor,sys,TRAIN,CAL
from b41_bank import cv2

RUNS = range(20)
IDX = [*range(11),11,13,15,17]
P = PERMS[3]


def split(points):
    if len(points)<12:
        return None
    initial = [points[((points-points.mean(0))**2).sum(1).argmax()]]
    for _ in range(2):
        dist = ((points[:,None]-np.array(initial))**2).sum(2)
        initial.append(points[dist.min(1).argmax()])
    centers = np.array(initial)
    for _ in range(12):
        assign = ((points[:,None]-centers)**2).sum(2).argmin(1)
        if np.bincount(assign,minlength=3).min()<3:
            return None
        new = np.array([points[assign==i].mean(0) for i in range(3)])
        if np.array_equal(new,centers):
            break
        centers = new
    return centers


def recover(pair,h,joint=False):
    clouds = []
    for frame,inv in zip(pair,np.linalg.inv(h)):
        y,x = np.where(frame>54)
        if len(x):
            uv = np.column_stack([x,y]).astype(float)
            clouds.append(cv2.perspectiveTransform(uv[:,None],inv)[:,0])
    if not clouds:
        return np.full((3,2),np.nan)
    objects = [split(np.concatenate(clouds))] if joint else [split(p) for p in clouds]
    good = [x for x in objects if x is not None]
    if not good:
        return np.full((3,2),np.nan)
    a = good[0]
    if len(good)==2:
        b = good[1][P]
        a = (a+b[((a-b)**2).sum((1,2)).argmin()])/2
    return a[a[:,0].argsort()]


def fill(c,frames,h,joint=False):
    z = c.copy()
    for t in np.where(~np.isfinite(c).all((1,2)))[0]:
        z[t] = recover(frames[t],h,joint)
    return z


def development(j):
    with np.load(ROOT/f'run{j:02d}.npz') as src:
        frames = src['frames']
        c = src['centers']
        h = src['hom']
        restored = np.stack([fill(c[i,m,IDX],frames[i,m,IDX],h[i]) for i in range(COUNT) for m in (0,1)])
        np.savez_compressed(ROOT/f'dev{j:02d}.npz',restored=restored,truth=np.repeat(src['truth'],2))
    print(j,flush=True)


def design(j):
    rng = np.random.default_rng(422000+j)
    return (43000000+100*j+rng.permutation(COUNT),rng.permutation(COUNT)<72,
            rng.uniform(.055,.11,COUNT),rng.integers(0,2,COUNT))


def test_scene(j):
    with np.load(ROOT/'design.npz') as d:
        hom = d['hom']
    seeds,mask,amps,modes = design(j)
    rows = []
    for seed,amp,mode in zip(seeds,amps,modes):
        pair,label,limits = sample(seed,amp)
        p = pair[mode]
        h,poly = setup(seed,3,True,hom)
        frames,drift,width = images(seed,p,P[label],h,poly,True)
        frames = frames[IDX]
        c,valid = extract(frames,h,3)
        rows.append((seed,label,p,limits[mode],h,len(poly),np.resize(poly,(24,2)),drift,width[IDX],
                     c,valid,frames,fill(c,frames,h),fill(c,frames,h,True)))
    keys = 'seed truth params bounds hom vertices poly drift width centers valid frames restored joint'.split()
    np.savez_compressed(ROOT/f'follow{j:02d}.npz',common=mask,**dict(zip(keys,map(np.stack,zip(*rows)))))
    print(j,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        if '--test' in sys.argv:
            np.savez_compressed(ROOT/'follow_design.npz',**dict(zip(['seed','common','amp','mode'],
                map(np.stack,zip(*(design(j) for j in RUNS))))))
            list(pool.map(test_scene,RUNS))
        else:
            list(pool.map(development,[*TRAIN,*CAL]))
