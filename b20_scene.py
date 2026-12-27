"""B20. Synchronous V003 fixture images with a custom metallic face shader."""
import sys
import itertools
from pathlib import Path
import cv2
import numpy as np
from b08_scene import XML,mj,adapter

cv2.setNumThreads(1)
ROOT = Path('b20')
W,H,D = 128,96,12
SPLITS = [(210000,900),(211000,240),(212000,400),(213000,400),(214000,400),(215000,360),(216000,240)]
SCENE = XML.split('<body')[0]+''.join(
    f'<body mocap="true"><geom type="box" size=".226 .226 .05" rgba=".35 .37 .39 1"/></body>'
    for _ in range(3))+'<geom type="box" size="1.15 .255 .02" pos="0 0 .25" rgba=".18 .18 .18 1"/></worldbody></mujoco>'
U,V = np.meshgrid(np.arange(D),np.arange(D))
CORNERS = np.float32([[-1,-1],[1,-1],[1,1],[-1,1]])
SQUARE = (CORNERS+1)*11.5


def fixture(edge):
    project,views = adapter(edge)
    assert tuple(views)==('overview','top')
    m = mj.MjModel.from_xml_string(SCENE)
    d = mj.MjData(m)
    frames,quads,eyes = [],[],[]
    with mj.Renderer(m,height=H,width=W) as r:
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        for t in (-1,0,1):
            d.mocap_pos[:] = [[x,t*.63,0] for x in (-.66,0,.66)]
            d.time = .4*(t+1)
            mj.mj_forward(m,d)
            for view in views:
                r.update_scene(d,camera=view)
                frames.append(r.render().copy())
                if t:
                    quads.append([[project(m,d,view,p+[.22*u,-.22*v,.05],W,H)[:2]
                                   for u,v in CORNERS] for p in d.mocap_pos])
                    eyes.append(d.cam_xpos[m.camera(view).id]-d.mocap_pos-[0,0,.05])
    return np.array(frames),np.float32(quads).reshape(2,2,3,4,2),np.float32(eyes).reshape(2,2,3,3)


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-6)


def surfaces(g,hard,twins):
    def pattern(size):
        a = np.stack([cv2.resize(g.normal(size=size),(24,24),interpolation=cv2.INTER_CUBIC)
                      for _ in range(3)])
        return (a-a.mean((1,2),keepdims=True))/a.std((1,2),keepdims=True)
    grain = pattern((9,9) if not hard else (14,5))
    relief = pattern((6,7))
    rough = np.clip(.31+.055*pattern((6,6)),.13,.5)
    dy,dx = np.gradient(relief,axis=(1,2))
    normal = unit(np.stack([-.09*dx,.09*dy,np.ones_like(dx)],-1))
    if twins:
        for v in (grain,rough,normal):
            v[:] = v[:1]
    return grain,rough,normal


def shade(surface,idx,eye,light,energy,shift,hard):
    grain,rough,normal = [v[idx] for v in surface]
    # Rotate and translate microscopic surface detail inside the registered face.
    for i,(x,y,angle) in enumerate(shift):
        rot = cv2.getRotationMatrix2D((11.5,11.5),angle,1.)
        rot[:,2] += (x,y)
        for v in (grain,rough,normal):
            v[i] = cv2.warpAffine(v[i],rot,(24,24),borderMode=cv2.BORDER_REFLECT)
    normal = unit(normal)
    grid = (np.arange(24)-11.5)*.44/23
    px,py = np.meshgrid(grid,-grid)
    view = unit(eye[:,None,None]-np.stack([px,py,px*0],-1))
    # Spatially varying GGX normal distribution, Schlick geometry approximation.
    half = unit(view+light)
    nh = (normal*half).sum(-1).clip(0,1)
    nl = (normal*light).sum(-1).clip(.001,1)
    nv = (normal*view).sum(-1).clip(.001,1)
    a2 = rough**4
    dist = a2/(np.pi*(nh**2*(a2-1)+1)**2)
    k = (rough+1)**2/8
    geom = nl/(nl*(1-k)+k)*nv/(nv*(1-k)+k)
    spec = energy*dist*geom/(4*nv)
    base = (.175+(.023 if hard else .037)*grain).clip(.03,.34)*(.45+.65*nl)
    return base,spec


def mapping(quads):
    maps = []
    for quad in quads.reshape(-1,4,2):
        h = cv2.getPerspectiveTransform(quad,SQUARE)
        x,y,w,l = cv2.boundingRect(quad)
        i,j = np.meshgrid(np.arange(x,x+w),np.arange(y,y+l))
        uv = cv2.perspectiveTransform(np.float32(np.stack([i,j],-1)),h)
        mask = (uv.min(-1)>=0)&(uv.max(-1)<=23)
        maps.append((j[mask],i[mask],uv[mask].reshape(-1,1,2)))
    return maps


def sample(seed,start,bg,maps,eyes,variant='full'):
    g = np.random.default_rng(seed)
    hard = start>=213000
    subtle = start>=217000
    stress = start>=212000
    twins = start in (215000,222000)
    surface = surfaces(g,hard,twins)
    if subtle:
        # Common tooling pattern plus independent residuals, no machine-readable marks.
        shared = surfaces(g,True,True)
        amount = .36 if start in (220000,221000,222000) else .50
        surface = tuple(amount*v+(1-amount)*common for v,common in zip(surface,shared))
    if start in (221000,222000):
        surface = tuple(np.swapaxes(v,1,2).copy() for v in surface)
        surface[2][...,[0,1]] = surface[2][...,[1,0]]
    # Identity permutation is independent of lighting, motion and noise.
    perm = np.random.default_rng(seed+900000).permutation(3)
    if twins:
        perm = np.array(list(itertools.permutations(range(3))))[(seed-start)%6]
    frames = np.repeat(bg[[0,1,4,5]].reshape(2,1,2,H,W,3),2,axis=1)
    meta = []
    clean = []
    for t in range(2):
        ids = np.arange(3) if t==0 else perm
        lim = 1.25 if hard else .55
        if subtle:
            lim = 2.0
        shift = g.uniform(-1,1,(3,3))*[lim,lim,lim*3]
        for flash in range(2):
            light = unit(np.array([g.uniform(-.32,.32),g.uniform(-.26,.88),1.]))
            energy = g.uniform(.14,.75) if stress else g.uniform(.08,.47)
            if subtle:
                energy *= 1.65
            if variant=='off':
                energy = 0
            if variant=='low':
                energy *= .08
            for j in range(2):
                gain = g.uniform(.58,1.63) if stress else g.uniform(.78,1.29)
                tint = g.uniform(.87,1.14,3)
                if variant=='unity':
                    gain,tint = 1.,np.ones(3)
                meta.append([*light,energy,gain,*tint])
                base,spec = shade(surface,ids,eyes[t,j],light,energy,shift,hard)
                rgb = (base[...,None]*[.92,.96,1.]+spec[...,None])*gain*tint
                rgb = np.sqrt(rgb.clip(0,1))*255+g.normal(0,2 if stress else 1,rgb.shape)
                for i in range(3):
                    y,x,uv = maps[6*t+3*j+i]
                    frames[t,flash,j,y,x] = cv2.remap(rgb[i].astype('f'),uv,None,cv2.INTER_LINEAR)[:,0].clip(0,255)
        # Fixture-axis surface reflectance target. Used in training and diagnostics only.
        clean.append(np.stack([cv2.resize(v[4:20,4:20],(D,D),interpolation=cv2.INTER_AREA)
                               for v in surface[0][ids]]))
    return frames,perm,np.float32(clean),np.float32(meta)


def patches(frames,quads):
    out = np.empty((len(frames),2,3,4,D,D,3),np.uint8)
    for t in range(2):
        for j in range(2):
            for i in range(3):
                h = cv2.getPerspectiveTransform(SQUARE,quads[t,j,i])
                xy = cv2.perspectiveTransform(np.float32(np.stack([U,V],-1)*16/D+4.17),h)
                for n in range(len(frames)):
                    for flash in range(2):
                        out[n,t,i,2*flash+j] = cv2.remap(frames[n,t,flash,j],xy,None,cv2.INTER_LINEAR)
    return out


def render(start,n,edge=None,variant='full'):
    bg,q,eye = fixture(edge)
    maps = mapping(q)
    rows = [sample(s,start,bg,maps,eye,variant) for s in range(start,start+n)]
    frames,ids,clean,meta = map(np.array,zip(*rows))
    tag = str(start) if variant=='full' else f'{start}_{variant}'
    unlit = {}
    if start>=217000:
        raw = np.stack([sample(s,start,bg,maps,eye,'off')[0] for s in range(start,start+n)])
        unlit['reference'] = patches(raw,q)
    np.savez_compressed(ROOT/f'{tag}.npz',**unlit,frames=frames,covered=bg[2:4],quads=q,eye=eye,
                        perm=ids,clean=clean,light=meta,patches=patches(frames,q),xml=SCENE)
    print(tag,flush=True)


if __name__=='__main__':
    for s,n in SPLITS:
        render(s,n,Path(sys.argv[1]) if len(sys.argv)>1 else None)
