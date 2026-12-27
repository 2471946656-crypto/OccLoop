"""Full RGB to moving memory. No per-frame coordinates as inputs."""
from b15 import np,train,encode,scores,P,ROOT as OLD
from pathlib import Path
import json

ROOT = Path('b16')
OFF = np.array([[0,0],[-1,0],[1,0],[0,-1],[0,1]])
G = (np.arange(6)-2.5)*.046
LATTICE = np.array([[x,y] for y in G for x in G])


def homography(a,b):
    rows = []
    for (x,y),(u,v) in zip(a,b):
        rows.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
    return np.r_[np.linalg.solve(rows,b.ravel()),1].reshape(3,3)


def project(h,p):
    q = p@h[:,:2].T+h[:,2]
    return q[...,:2]/q[...,2:]


def locate(top,diameter,verify=None):
    # Global square-window search on chromatic pixels. Separate peaks by NMS.
    mask = np.ptp(top,axis=2)>42
    support = top.max(2)>35
    d = int(round(diameter))
    centers = []
    for i in range(3 if verify is None else 6):
        a = np.pad(mask,((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
        mass = a[d:,d:]-a[:-d,d:]-a[d:,:-d]+a[:-d,:-d]
        y,x = np.unravel_index(mass.argmax(),mass.shape)
        if mass[y,x]<d*d*.23:
            return None
        # Average near-maximum locations to reduce the edge bias of an occluder.
        y0,x0 = max(0,y-d//2),max(0,x-d//2)
        iy,ix = np.where(mass[y0:y+d//2+1,x0:x+d//2+1]>=mass[y,x]*.98)
        u,v = x0+ix.mean()+(d-1)/2,y0+iy.mean()+(d-1)/2
        # Refine within the selected component using visible silhouette edges.
        col = int(round(u))
        lo,hi = max(0,int(v-.83*d)),min(len(top),int(v+.83*d)+1)
        stripe = support[lo:hi,max(0,col-d//3):col+d//3+1].mean(1)>.55
        mid = int(round(v))-lo
        if stripe[mid]:
            left = right = mid
            while left>0 and stripe[left-1]:
                left -= 1
            while right+1<len(stripe) and stripe[right+1]:
                right += 1
            if .85*d<right-left+1<1.30*d:
                v = lo+(left+right)/2
        if verify is None or verify(u,v):
            centers.append([u,v])
            if len(centers)==3:
                break
        mask[max(0,int(v-.8*d)):int(v+.8*d),max(0,int(u-.8*d)):int(u+.8*d)] = False
    return np.array(sorted(centers,key=lambda c:-c[1])) if len(centers)==3 else None


def sample(frames,cal,corners,check=False):
    inv = homography(cal[1],corners)
    hs = [homography(corners,c) for c in cal]
    diameter = .276*hs[1][0,0]
    n = len(frames)
    centers = np.zeros((n,2,3,2))
    valid = np.ones(n,bool)
    x = np.zeros((n,2,3,36,10,3),dtype='f')
    for t in range(2):
        for i,image in enumerate(frames[:,4*t+1]):
            def confirm(u,v):
                a,b = np.rint(project(hs[0],project(inv,np.array([u,v])))).astype(int)
                r = int(round(.55*diameter))
                piece = frames[i,4*t,max(0,b-r):b+r,max(0,a-r):a+r]
                return (np.ptp(piece,axis=2)>42).sum()>.14*diameter**2
            found = locate(image,diameter,confirm if check else None)
            if found is None:
                valid[i] = False
            else:
                centers[i,t] = found
        xyz = project(inv,centers[:,t])[:,:,None,:]+LATTICE
        for v,h in enumerate(hs):
            uv = np.rint(project(h,xyz)).astype(int)[...,None,:]+OFF
            u,row = uv[...,0],uv[...,1]
            valid &= ((u>=0)&(u<256)&(row>=0)&(row<192)).all((1,2,3))
            x[:,t,:,:,5*v:5*v+5] = frames[np.arange(n)[:,None,None,None],4*t+v,
                                           row.clip(0,191),u.clip(0,255)]
    return x,centers,valid


def data(start):
    with np.load(ROOT/f'{start}.npz') as f:
        x,c,valid = sample(f['frames'],f['cal'],f['corners'])
        truth = (f['truth'][:,None]==P).all(2).argmax(1)
        err = np.linalg.norm(c-f['centers'],axis=3)
    return x,c,valid,truth,err


def invariant(x):
    # Per-part illumination normalization. Preserve local luminance and saturation.
    s = np.ptp(x,axis=-1)
    lum = x.mean(-1)
    mu = np.median(lum,axis=(3,4),keepdims=True)
    sat = np.median(s,axis=(3,4),keepdims=True)
    return np.stack([(lum-mu)/24,s/80,(s-sat)/50],-1).astype('f')


def predict(x,w,mode=(1,1)):
    d,cache = encode(w,x[:,0],mode[0])
    q,_ = encode(w,x[:,1],mode[1])
    return scores(d,q)[0].argmax(1),cache[3],d


def fit(x,y):
    for name,mode in [('select',[1,1]),('uniform',[0,0])]:
        w = train(invariant(x),y,mode)
        np.savez(ROOT/f'{name}.npz',*w)


if __name__=='__main__':
    x,c,v,y,e = data(160000)
    print(v.sum(),np.percentile(e,[50,95,99]),(e.max((1,2))>5).sum(),flush=True)
    fit(x[v],y[v])
