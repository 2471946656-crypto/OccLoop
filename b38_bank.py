"""Delayed stereo audit from previously unseen hidden timestamps and later exit frames."""
import b37_bank
from b37_bank import np,Path,ProcessPoolExecutor,sys,render,PERM
import cv2

ROOT = Path('b38')
RUNS = range(36,52)
ODD = np.array([1,3,5,7])
FUTURE = np.array([1.65,1.70])


def per_view(pair,inv,initial):
    # Common anonymous initialization. Update each projected foreground separately.
    views = []
    for image,H in zip(pair,inv):
        y,x = np.where(image>60)
        points = cv2.perspectiveTransform(np.float32(np.stack([x,y],1))[:,None],H)[:,0]
        z = initial.copy()
        for _ in range(3):
            ids = ((points[:,None]-z[None])**2).sum(-1).argmin(1)
            if min(np.bincount(ids,minlength=3))<8:
                return np.full((2,3,2),np.nan)
            z = np.stack([points[ids==i].mean(0) for i in range(3)])
        views.append(z)
    return np.array(views)


def build(job):
    j,edge = job
    b37_bank.ROOT = ROOT
    b37_bank.build(job)
    with np.load(ROOT/f'run{j}.npz') as f:
        h = f['hom']
        inv = np.linalg.inv(h)
        delayed,after,frames = [],[],[]
        for seed,p,label,imgs,x,obs in zip(f['seed'],f['params'],f['label'],f['frames'],f['centers'],f['observed']):
            delayed.append([per_view(imgs[23+k],inv,x[k]) for k in ODD])
            future = render(seed+42000000,p,PERM[label],True,h,True,FUTURE)
            outside = obs[...,:2].mean(1)
            after.append([per_view(img,inv,outside[-1]+(t-1.6)*10*(outside[-1]-outside[-2]))
                          for img,t in zip(future,FUTURE)])
            frames.append(future)
    np.savez_compressed(ROOT/f'extra{j}.npz',audit=delayed,after=after,frames=frames)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,[(j,Path(sys.argv[1])) for j in RUNS]))
