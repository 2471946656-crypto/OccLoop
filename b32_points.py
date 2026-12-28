"""Anonymous 2-D centers of three disks. No simulated positions used in extraction."""
import cv2
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from b32_bank import ROOT,DEV,TEST

cv2.setNumThreads(1)


def centers(pair,inv):
    masks = np.uint8(pair>60)
    distance = cv2.distanceTransform(masks[1],cv2.DIST_L2,5)
    yy,xx = np.where(masks[1])
    top = np.float32(np.stack([xx,yy],1))
    strength = distance[yy,xx]
    starts = []
    for _ in range(3):
        v = top[strength.argmax()]
        starts.append(v)
        strength[((top-v)**2).sum(1)<5**2] = -1
    c = cv2.perspectiveTransform(np.float32(starts)[:,None],inv[1])[:,0]
    clouds = []
    for m,h in zip(masks,inv):
        y,x = np.where(m)
        clouds.append(cv2.perspectiveTransform(np.float32(np.stack([x,y],1))[:,None],h)[:,0])
    z = np.concatenate(clouds)
    for _ in range(5):
        ids = ((z[:,None]-c[None])**2).sum(-1).argmin(1)
        cnt = np.bincount(ids,minlength=3)
        assert cnt.min()>=15
        nxt = np.stack([np.bincount(ids,weights=u,minlength=3)/cnt for u in z.T],1)
        if np.max(np.abs(nxt-c))<1e-6:
            break
        c = nxt
    return c[np.argsort(c[:,0])]


def build(s):
    inv = np.linalg.inv(np.load(ROOT/f'tracks{s}.npz')['hom'])
    rows = []
    for path in sorted(ROOT.glob(f'images{s}_*.npz')):
        with np.load(path) as f:
            for seq in f['frames']:
                rows.append([centers(pair,inv) for pair in seq[23:]])
    np.savez_compressed(ROOT/f'points{s}.npz',centers=np.stack(rows))
    print(s,len(rows),flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build,(DEV,)+TEST))
