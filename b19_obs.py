"""Identical, label-free RGB regions for every method."""
import cv2
import numpy as np
from b19_scene import ROOT,SPLITS,T

cv2.setNumThreads(1)
K = 9


def regions(im):
    # Connect adjacent chromatic pixels with similar normalized colors.
    v = im.astype(np.float32)
    ch = v/(v.sum(-1,keepdims=True)+1)
    active = (np.ptp(ch,2)>.102)&(v.max(2)>24)
    graph = np.zeros((143,191),np.uint8)
    graph[::2,::2] = active
    for ax,loc in [(0,(slice(1,None,2),slice(None,None,2))),
                   (1,(slice(None,None,2),slice(1,None,2)))]:
        graph[loc] = (np.abs(np.diff(ch,axis=ax)).max(2)<.065)&(np.diff(active,axis=ax)==0)&(
            active[:-1] if ax==0 else active[:,:-1])
    _,lab = cv2.connectedComponents(graph,connectivity=4)
    tags = lab[::2,::2]
    y,x = np.where(active)
    vals = tags[y,x]
    rows = []
    for k in np.flatnonzero(np.bincount(vals)>=5):
        sel = vals==k
        a,b = x[sel],y[sel]
        w,h = np.ptp(a)+1,np.ptp(b)+1
        if max(w,h)>15:
            continue
        rgb = v[b,a]
        mean = rgb.mean(0)
        l = rgb.mean(1)
        rows.append([a.mean(),b.mean(),*mean,len(a),len(a)/(w*h),min(w,h)/max(w,h),
                     l.std()/(1+l.mean()),np.ptp(mean)/(mean.max()+1)])
    out = np.zeros((K,10),np.float32)
    rows = sorted(rows,key=lambda r:-r[5])[:K]
    if rows:
        out[:len(rows)] = rows
    return out


def prepare(s):
    with np.load(ROOT/f'{s}.npz') as f:
        frames = f['frames'][:,[1,0,5,4]]
    x = np.stack([regions(im) for im in frames.reshape(-1,72,96,3)])
    np.savez_compressed(ROOT/f'obs{s}.npz',x=x.reshape(-1,2,2,K,10))
    print(s,flush=True)


def load(s):
    with np.load(ROOT/f'obs{s}.npz') as f:
        x = f['x']
    with np.load(ROOT/f'{s}.npz') as f:
        return x,f['points'][:,[0,2],1,:4],f['angles']


if __name__=='__main__':
    for s,n in SPLITS:
        prepare(s)
