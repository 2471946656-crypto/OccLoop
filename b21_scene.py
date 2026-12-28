"""V003 two-view potential outcomes. Five exit lights include one mandatory probe."""
import sys
from pathlib import Path
import cv2
import numpy as np
from b20_scene import fixture,mapping,surfaces,shade,unit,SQUARE,U,V,D,H,W,SCENE

ROOT = Path('b21')
SPLITS = [(230000,1000),(231000,300),(232000,600),(233000,600),(234000,600),(235000,600),(236000,600),(237000,900),(238000,900),(239000,900)]
# Equal flash power and symmetric selectable directions. Last four are alternatives.
LIGHTS = np.array([[-.37,.38,1],[.37,.38,1],[0,.34,1],
                   [-.32,.06,1],[.32,.06,1],[-.32,.68,1],[.32,.68,1]])


def latent(seed,start,twin,independent=False,repeat=0):
    g = np.random.default_rng(seed)
    perm = np.random.default_rng(seed+900000).permutation(3)
    rotated = start in (233000,234000,236000,238000,239000)
    private = surfaces(g,True,twin)
    shared = surfaces(g,True,True)
    a = g.uniform(.28,.5) if start not in (234000,239000) else g.uniform(.23,.41)
    material = tuple(a*v+(1-a)*q for v,q in zip(private,shared))
    if rotated:
        material = tuple(np.swapaxes(v,1,2).copy() for v in material)
        material[2][...,[0,1]] = material[2][...,[1,0]]
    # A common latent tilt of the normal field changes which light causes glare.
    tilt = g.uniform([-.19,-.12],[.19,.12])
    material[2][...,:2] += tilt
    shift = g.uniform(-1,1,(2,3,3))*[2,2,6]
    gain = g.uniform(.64,1.55,(2,2,1))*g.uniform(.88,1.12,(2,2,3))
    power = g.uniform(.58,1.26) * (1.3 if start in (234000,239000) else 1.)
    # Common random numbers for counterfactual exit choices.
    noise = g.normal(0,2.5,(4,2,3,24,24,3))
    if independent:
        noise = g.normal(0,2.5,(7,2,3,24,24,3))
    if repeat:
        assert independent
        noise[3:] = np.random.default_rng([seed,repeat,24]).normal(0,2.5,noise[3:].shape)
    return material,perm,a,tilt,power,gain,shift,noise


def episode(seed,start,twin,bg,maps,eye,independent=False,repeat=0):
    material,perm,a,tilt,power,gain,shift,noise = latent(seed,start,twin,independent,repeat)
    frames = bg[[0,1,0,1]+[4,5]*5].copy().reshape(7,2,H,W,3)
    for f,light in enumerate(LIGHTS):
        t = int(f>=2)
        ids = perm if t else np.arange(3)
        for j in range(2):
            diffuse,spec = shade(material,ids,eye[t,j],unit(light),power,shift[t],True)
            rgb = (diffuse[...,None]*[.92,.96,1]+spec[...,None])*gain[t,j]
            pixel = np.sqrt(rgb.clip(0,1))*255+noise[f if independent else min(f,3),j]
            for i in range(3):
                y,x,uv = maps[6*t+3*j+i]
                frames[f,j,y,x] = cv2.remap(pixel[i].astype('f'),uv,None,cv2.INTER_LINEAR)[:,0].clip(0,255)
    return frames,perm,np.r_[a,tilt,power,gain.ravel(),shift.ravel()]


def crop(frames,q):
    bank = np.empty((len(frames),7,3,2,D,D,3),np.uint8)
    for t in range(2):
        for j in range(2):
            for i in range(3):
                h = cv2.getPerspectiveTransform(SQUARE,q[t,j,i])
                xy = cv2.perspectiveTransform(np.float32(np.stack([U,V],-1)*16/D+4.17),h)
                for n in range(len(frames)):
                    for f in (range(2) if not t else range(2,7)):
                        bank[n,f,i,j] = cv2.remap(frames[n,f,j],xy,None,cv2.INTER_LINEAR)
    return bank


def render(start,n,edge=None):
    bg,q,eye = fixture(edge)
    maps = mapping(q)
    twins = np.random.default_rng(start+710000).permutation(n)<n//5
    rows = [episode(start+i,start,twin,bg,maps,eye) for i,twin in enumerate(twins)]
    frames,perm,env = map(np.array,zip(*rows))
    np.savez_compressed(ROOT/f'{start}.npz',frames=frames,patches=crop(frames,q),quads=q,
                        eye=eye,perm=perm,twins=twins,env=env,xml=SCENE,lights=LIGHTS,covered=bg[2:4])
    print(start,flush=True)


if __name__=='__main__':
    for start,n in SPLITS:
        render(start,n,Path(sys.argv[1]) if len(sys.argv)>1 else None)
