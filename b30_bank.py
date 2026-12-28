"""V003 registered RGB views. Four repeated future draws; actual camera reprojection."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from b20_scene import mj,SCENE,adapter,CORNERS,H,W,SQUARE,U,V,D,fixture,mapping,shade,unit
from b21_scene import latent,LIGHTS

ROOT = Path('b30')
TEST = (320000,321000,322000)
N,R = 600,4
MODES = ('light0','light1','light2','light3','repeat','translate','baseline','time')


def geometry(edge):
    project,views = adapter(edge)
    bg,q,eye = fixture(edge)
    model = mj.MjModel.from_xml_string(SCENE)
    d = mj.MjData(model)
    base = model.cam_pos.copy()
    quads,eyes = [q[0],q[1]],[eye[0],eye[1]]
    # Translate rigid rig; separate cameras laterally; advance belt by 0.07.
    for dx,dy in [((.32,.32),0),((-.32,.32),0),((0,0),.07)]:
        model.cam_pos[:] = base
        for j,v in enumerate(views):
            model.cam_pos[model.camera(v).id,0] += dx[j]
        d.mocap_pos[:] = [[x,.63+dy,0] for x in (-.66,0,.66)]
        mj.mj_forward(model,d)
        quads.append(np.float32([[[project(model,d,v,p+[.22*u,-.22*w,.05],W,H)[:2]
                                  for u,w in CORNERS] for p in d.mocap_pos] for v in views]))
        eyes.append(np.float32([d.cam_xpos[model.camera(v).id]-d.mocap_pos-[0,0,.05] for v in views]))
    quads,eyes = np.stack(quads),np.stack(eyes)
    assert (quads>=0).all() and (quads<np.array([W,H])).all()
    maps = mapping(quads)
    xy = [cv2.perspectiveTransform(np.float32(np.stack([U,V],-1)*16/D+4.17),
                                   cv2.getPerspectiveTransform(SQUARE,v)) for v in quads.reshape(-1,4,2)]
    return bg,quads,eyes,maps,xy


def render(seed,profile,twin,geo,planned=None,override=None):
    bg,q,eyes,maps,xy = geo
    material,perm,a,tilt,power,gain,shift,noise = latent(seed,profile,twin,True)
    if override is not None:
        perm = np.asarray(override)
    poses = [0,0,1,1,1,1,1,1,2,3,4] if planned is None else [1,2,3,4]
    full = np.empty((R,len(poses),3,2,D,D,3),np.uint8)
    # Noise matches B24 draws for existing lights; four alternative modes
    # use common random numbers so their differences isolate geometry.
    draws = [noise[3:]]+[np.random.default_rng([seed,r,24]).normal(0,2.5,noise[3:].shape) for r in range(1,R)]
    shared = np.random.default_rng([seed,30]).normal(0,2.5,(R,2,3,24,24,3))
    for kpose,pose in enumerate(poses):
        f = kpose if planned is None else 3+planned
        t = int(f>=2)
        ids = perm if t else np.arange(3)
        light = LIGHTS[f if f<7 else 2]
        for j in range(2):
            diffuse,spec = shade(material,ids,eyes[pose,j],unit(light),power,shift[t],True)
            rgb = (diffuse[...,None]*[.92,.96,1]+spec[...,None])*gain[t,j]
            signal = np.sqrt(rgb.clip(0,1))*255
            for r in range(1 if f<3 else R):
                eps = noise[f,j] if f<3 else draws[r][f-3,j] if f<7 else shared[r,j]
                frame = bg[4*t+j].copy() if pose<=1 else np.zeros((H,W,3),np.uint8)
                for i in range(3):
                    k = 6*pose+3*j+i
                    y,x,uv = maps[k]
                    frame[y,x] = cv2.remap((signal[i]+eps[i]).astype('f'),uv,None,cv2.INTER_LINEAR)[:,0].clip(0,255)
                for i in range(3):
                    full[r,kpose,i,j] = cv2.remap(frame,xy[6*pose+3*j+i],None,cv2.INTER_LINEAR)
    if planned is None:
        full[1:,:3] = full[0,:3]
    return full,perm,np.r_[a,tilt,power,gain.ravel(),shift.ravel()]


def build(s,p,edge):
    geo = geometry(edge)
    twins = np.random.default_rng(s+710000).permutation(N)<N//5
    patch,perm,env = map(np.stack,zip(*(render(s+i,p,t,geo) for i,t in enumerate(twins))))
    for r in range(R):
        np.savez_compressed(ROOT/f'patch{s}_{r}.npz',patch=patch[:,r],perm=perm,env=env,twins=twins,
                            quads=geo[1],eye=geo[2])
    print(s,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build,TEST,(237000,238000,239000),[Path(sys.argv[1])]*3))
