"""Two V003 pinhole views of controlled planar carriers crossing in an opaque tunnel."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import numpy as np
import cv2
from b08_scene import XML,adapter,mj

cv2.setNumThreads(1)
ROOT = Path('b31')
W,H = 160,120
T = np.arange(-6,17)/10.
PERM = np.array(list(permutations(range(3))))
RADIUS = .057
COVER = .393
SPLITS = {330000:(1440,80),340000:(360,20),350000:(600,50),360000:(600,50)}
# Each split adds six permutations for each of K twin and K distinct families.
SCENE = XML.split('<body')[0]+'</worldbody></mujoco>'


def cameras(edge=None):
    project,views = adapter(edge)
    m = mj.MjModel.from_xml_string(SCENE)
    d = mj.MjData(m)
    mj.mj_forward(m,d)
    corners = np.float32([[-1,-1],[-1,1],[1,1],[1,-1]])
    transforms = []
    for view in views:
        uv = np.float32([project(m,d,view,[x,y,0],W,H)[:2] for x,y in corners])
        transforms.append(cv2.getPerspectiveTransform(corners,uv))
    return np.array(transforms)


def motion(t,params,perm):
    # perm[j] is the entering identity at exit j. Arrays returned in identity order.
    x0,x1,u0,u1,w0,w1,lanes,bend = params
    j = np.argsort(perm)
    t = np.asarray(t)[:,None]
    r = t.clip(0,1)
    f = r*r*(3-2*r)
    x = (1-f)*x0+f*x1[j]+r*(1-r)*((1-r)*u0-r*u1[j])
    x = np.where(t<0,x0+t*u0+.5*t*t*w0,x)
    x = np.where(t>1,x1[j]+(t-1)*u1[j]+.5*(t-1)**2*w1[j],x)
    y = .59*(t-.5)+bend*np.sin(np.pi*t)+lanes*16*(r*(1-r))**2
    return np.stack([x,y],-1)


def bounds(params,perm):
    dt = .002
    z = motion(np.arange(-300,801)*dt,params,perm)
    v = np.diff(z,axis=0)/dt
    a = np.diff(v,axis=0)/dt
    dist = np.linalg.norm(z-np.roll(z,1,axis=1),axis=2).min()
    speed = np.linalg.norm(v,axis=2).max()
    accel = np.linalg.norm(a,axis=2).max()
    valid = (dist>2*RADIUS+.006 and speed<1.65 and accel<8.0 and np.abs(z[:,:,0]).max()<.735
             and np.abs(z[300:801,:,1]).max()+RADIUS<COVER-.004 and v[:,:,1].min()>.015)
    return valid,np.array([dist,speed,accel,v[:,:,1].min()])


def sample(seed,kind,shift):
    # Independent permutation stream. Counterfactual families must admit all six.
    rng = np.random.default_rng(seed)
    pick = np.random.default_rng(seed+990000).integers(6)
    choices = [pick] if kind==0 else range(6)
    for _ in range(3000):
        x0,x1 = np.arange(-1,2)*.31+rng.uniform(-.035,.035,(2,3))
        u0,u1 = rng.normal(0,.065 if not shift else .095,(2,3))
        if not kind:
            perm = PERM[pick]
            u0 += (x1[np.argsort(perm)]-x0)*rng.uniform(.12,.53)
            u1 += (x1-x0[perm])*rng.uniform(.38,.78)
        w0,w1 = rng.uniform(-.20,.20,(2,3))*(1.5 if shift else 1.)
        lanes = rng.permutation([-1,0,1])*rng.uniform(.147,.157)
        params = np.array([x0,x1,u0,u1,w0,w1,lanes,np.full(3,rng.uniform(-.014,.014))])
        limits = [bounds(params,PERM[j]) for j in choices]
        if all(v for v,_ in limits):
            return params,list(choices),np.stack([b for _,b in limits])
    raise ValueError((seed,kind))


def render(seed,params,perm,twin,hom,shift=False,windows=None,offset=None):
    rng = np.random.default_rng(seed+880000)
    # Shared machined pattern plus fine variation. No tags or identity colors.
    base = rng.normal(size=(5,5))
    texture = np.stack([cv2.resize(base+.68*rng.normal(size=(5,5)),(16,16),interpolation=cv2.INTER_CUBIC)
                        for _ in range(3)])
    if twin:
        texture[:] = texture[0]
    tex = np.clip(166+28*texture,96,232)
    gain = rng.uniform(.83,1.14,(2,2))
    if windows is not None: rng = np.random.default_rng(seed+1770000)
    times = T if windows is None else np.asarray(windows)
    path = motion(times,params,perm)
    if offset is not None:
        path[:,:,0] += offset
    frames = np.full((len(times),2,H,W),19,np.uint8)
    # The mask is an opaque projected strip immediately above the working plane.
    yy,xx = np.indices((H,W),dtype=np.float32)
    for j,h in enumerate(hom):
        plane = cv2.perspectiveTransform(np.stack([xx,yy],-1),np.linalg.inv(h))
        tunnel = (abs(plane[:,:,1])<=COVER) & (windows is None)
        frames[:,j,tunnel] = 43
        uv = cv2.perspectiveTransform(path.reshape(-1,1,2),h).reshape(len(times),3,2)
        for t in (np.where((T<0)|(T>1))[0] if windows is None else range(len(times))):
            # Draw in spatial order so sensor noise never carries identity.
            for i in np.argsort(path[t,:,0]):
                x,y = np.rint(uv[t,i]).astype(int)
                box = np.s_[max(y-8,0):y+9,max(x-8,0):x+9]
                delta = (plane[box]-path[t,i])/RADIUS
                visible = ((delta**2).sum(-1)<=1)&~tunnel[box]
                if not visible.any():
                    continue
                vals = cv2.remap(tex[i].astype('f'),np.float32(7.5*(delta+1)),None,cv2.INTER_LINEAR)
                spec = (42 if not shift else 80)*np.exp(-8*(delta[:,:,0]-.3*j-.1*np.sin(3*times[t]))**2)
                noise = rng.normal(0,4 if not shift else 7,vals.shape)
                vals = vals*gain[int(times[t]>.5),j]+spec+noise
                frames[t,j][box][visible] = vals[visible].clip(71,255)
    return frames


def build(s,edge):
    hom = cameras(edge)
    n,k = SPLITS[s]
    rows = []
    chunk = []
    for family in range(n+2*k):
        kind = 0 if family<n else 1 if family<n+k else 2
        seed = s+family
        twin = kind==1 or (kind==0 and family%2==0)
        params,choices,lim = sample(seed,kind,s==360000)
        for j,label in enumerate(choices):
            frames = render(seed,params,PERM[label],twin,hom,s==360000)
            rows.append((seed,kind,twin,label,params,lim[j]))
            chunk.append(frames)
            if len(chunk)==120:
                np.savez_compressed(ROOT/f'images{s}_{len(rows)//120-1:02}.npz',frames=np.stack(chunk))
                chunk = []
    assert not chunk
    np.savez_compressed(ROOT/f'tracks{s}.npz',hom=hom,time=T,
                        **dict(zip(('seed','kind','twin','label','params','bounds'),map(np.stack,zip(*rows)))))
    print(s,len(rows),flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,SPLITS,[Path(sys.argv[1]) if len(sys.argv)>1 else None]*4))
