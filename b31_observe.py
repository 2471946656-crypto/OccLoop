"""No labels or simulated coordinates. Segment foreground and register image crops."""
from b31_scene import ROOT,W,H,T,SPLITS,ProcessPoolExecutor,np,cv2

VISIBLE = [0,1,2,3,4,18,19,20,21,22]


def observe(im,h,inv):
    y,x = np.where(im>60)
    xy = np.stack([x,y],1).astype('f')
    world = cv2.perspectiveTransform(xy[:,None],inv)[:,0]
    order = np.argsort(world[:,0])
    cuts = np.sort(np.argsort(np.diff(world[order,0]))[-2:]+1)
    groups = np.split(order,cuts)
    if min(map(len,groups))<8 or max(np.ptp(world[g,0]) for g in groups)>.14:
        u = world[:,0]
        left,right = u.min()+.05,u.max()-.05
        mid = u[(u>left+.063)&(u<right-.063)]
        centers = np.array([left,np.median(mid) if len(mid) else (left+right)/2,right])
        for _ in range(5):
            ids = np.abs(u[:,None]-centers).argmin(1)
            trial = [np.where(ids==i)[0] for i in range(3)]
            if not all(map(len,trial)):
                break
            groups = trial
            centers = np.array([u[g].mean() for g in groups])
    center = np.stack([world[g].mean(0) for g in groups])
    # Correct vertical displacement of the visible segment at the tunnel edge
    # using the outer edge of each disk. Horizontal center is always observed.
    for c,g in zip(center,groups):
        if abs(c[1])<.45:
            c[1] = np.sign(c[1])*(np.abs(world[g,1]).max()-.049)
    off = np.linspace(-.033,.033,6,dtype='f')
    grid = np.stack(np.meshgrid(off,off),-1)
    uv = cv2.perspectiveTransform((center[:,None,None]+grid).reshape(18,6,2),h)
    vals = cv2.remap(im.astype('f'),uv,None,cv2.INTER_LINEAR).reshape(3,36)
    return np.column_stack([center,[len(g) for g in groups],vals]).astype('f')


def extract(frames,hom):
    inv = np.linalg.inv(hom)
    return np.array([[observe(frames[t,j],hom[j],inv[j]) for j in range(2)] for t in VISIBLE])


def build(s):
    hom = np.load(ROOT/f'tracks{s}.npz')['hom']
    rows = []
    for path in sorted(ROOT.glob(f'images{s}_*.npz')):
        with np.load(path) as f:
            for im in f['frames']:
                rows.append(extract(im,hom))
    x = np.stack(rows)
    np.savez_compressed(ROOT/f'observed{s}.npz',measure=x)
    print(s,x.shape,x[:,:,:,:,2].min(),flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,SPLITS))
