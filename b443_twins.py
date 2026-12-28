"""Four different physical histories hidden between shutters. Separate equal-cost intervention."""
import json
from pathlib import Path
import numpy as np
from numpy.polynomial import Polynomial
from b41_bank import VIDEO,H,W,cv2,setup,extract,images
from b44_bank import ROOT,TIME,IDX,limits,P,fill

OUT = ROOT/'check'
TWIN = OUT/'twins'
TAU = .34
SHIFT = (1/8,7/8)
STANDARD = (3/8,5/8)
N = 80
SEEDS = 64000000+np.random.default_rng(443935).permutation(N)
MASK = np.random.default_rng(443936).permutation(N)<72


def extrema(poly):
    # All stationary points in the normalized interval plus both endpoints.
    r = poly.deriv().roots()
    z = poly(np.r_[0.,1.,r.real[(abs(r.imag)<1e-8)&(r.real>0)&(r.real<1)]])
    return float(z.min()),float(z.max())


def envelope():
    # Bounds by polynomial extrema, in addition to the original sampled constraints.
    t = Polynomial([0.,1.])
    f = t**3*(10-15*t+6*t*t)
    g = 16*t**2*(1-t)**2
    d = (.275*(1-2*f))**2+(.125*g)**2
    vx = .315*f.deriv()/TAU
    vy = .0635*g.deriv()/TAU
    a2 = (vx.deriv()/TAU)**2+(vy.deriv()/TAU)**2
    v2 = vx**2+(.59+vy)**2
    return [np.sqrt(extrema(d)[0]),np.sqrt(extrema(v2)[1]),np.sqrt(extrema(a2)[1]),
            extrema(.59+vy)[0]]


def parameters(seed,mode):
    rng = np.random.default_rng(seed+600000)
    dx = rng.uniform(.275,.315)
    center = rng.uniform(-.024,.024)
    lane = rng.uniform(.0625,.0635)
    pair = int(rng.integers(2))
    return np.array([dx,center,lane,pair,mode&1,mode>>1])


def swaps(p):
    pair = int(p[3])
    return [(pair,0.,bool(p[4])),(1-pair,1-TAU,bool(p[5]))]


def truth(p):
    perm = np.arange(3)
    for i,_,active in swaps(p):
        if active:
            perm[[i,i+1]] = perm[[i+1,i]]
    return np.where((P==perm).all(1))[0][0]


def path(times,p,perm=None):
    dx,center,lane = p[:3]
    t = np.asarray(times)
    slots = center+np.arange(-1,2)*dx
    x = np.tile(slots,(len(t),1))
    y = np.tile(.59*(t[:,None]-.5),(1,3))
    ids = np.arange(3)
    for i,start,active in swaps(p):
        if not active:
            continue
        u = ((t-start)/TAU).clip(0,1)
        f = u**3*(10-15*u+6*u**2)
        bypass = lane*16*(u*(1-u))**2
        left,right = ids[i:i+2]
        for old,new,sgn,key in [(i,i+1,1,left),(i+1,i,-1,right)]:
            x[:,key] = np.where(u==0.,x[:,key],np.where(u==1.,slots[new],slots[old]+sgn*dx*f))
            y[:,key] += sgn*bypass
        ids[[i,i+1]] = ids[[i+1,i]]
    if perm is not None:
        np.testing.assert_array_equal(perm,ids)
    return np.stack([x,y],-1)


def render(seed,p,h,poly,schedule):
    # Same random streams as b41_bank.images with explicit inner observation times.
    # Verify the unshifted render against that original code at the pixel level.
    rng = np.random.default_rng(seed+2000000)
    ticks = np.r_[VIDEO,np.tile([5/8,6/8],4)]
    drift = rng.uniform(-2,2,(2,2))
    width = rng.uniform(.02,.066,len(ticks))[IDX]
    t = ticks[IDX]
    t[10] = schedule[0]
    t[11:] = schedule[1]
    times = t[:,None]+width[:,None]*np.array([-.5,0,.5])
    xyz = path(times.ravel(),p).reshape(len(t),3,3,2)
    corners = xyz[...,None,:]+poly
    frames = np.zeros((len(t),2,H,W),np.uint8)
    for j,view in enumerate(h):
        uv = cv2.perspectiveTransform(corners.reshape(-1,1,2),view).reshape(corners.shape)
        uv += ((t+.6)/2.2)[:,None,None,None,None]*drift[j]
        for k,(frame,shutter) in enumerate(zip(frames[:,j],uv)):
            layers = np.zeros((3,H,W),np.uint8)
            for layer,polygons in zip(layers,np.rint(16*shutter).astype('i')):
                for polygon in polygons:
                    cv2.fillConvexPoly(layer,polygon,150,shift=4)
            image = cv2.add(cv2.addWeighted(layers[0],1/3,layers[1],1/3,0),layers[2]//3)
            y,x = np.nonzero(image)
            noise = np.random.default_rng([int(seed),420,j,int(IDX[k])])
            exposure = noise.uniform(.45,1.55)
            stripe = 165*np.maximum(0,np.cos(.42*x+.21*y+noise.uniform(0,2*np.pi)))**6
            signal = image[y,x]*(1+stripe/150)*exposure
            frame[y,x] = (signal+noise.normal(0,12,(H,W))[y,x]).clip(0,255).astype('u1')
    return frames,width,drift


def carrier(seed,hom):
    h,poly = setup(seed,3,True,hom)
    params,labels,limits_,shifted,restored = [],[],[],[],[]
    for k in range(4):
        p = parameters(seed,k)
        y = truth(p)
        z = path(TIME,p,P[y])
        params.append(p)
        labels.append(y)
        limits_.append(limits(z))
        ordinary,width,drift = render(seed,p,h,poly,STANDARD)
        reference,d,w = images(seed,p,P[y],h,poly,True,path,locked=True)
        np.testing.assert_array_equal(reference[IDX],ordinary)
        np.testing.assert_array_equal(w[IDX],width)
        np.testing.assert_array_equal(d,drift)
        if k==0:
            locked = ordinary
        np.testing.assert_array_equal(locked,ordinary)
        moved,w,d = render(seed,p,h,poly,SHIFT)
        np.testing.assert_array_equal(width,w)
        np.testing.assert_array_equal(drift,d)
        np.testing.assert_array_equal(moved[:10],locked[:10])
        c,_ = extract(moved,h,3)
        shifted.append(moved[10:])
        restored.append(fill(c,moved,h))
    assert len(set(labels))==4
    c,_ = extract(locked,h,3)
    return dict(seed=seed,hom=h,params=params,truth=labels,bounds=limits_,
                frames=locked,shifted=shifted,restored=fill(c,locked,h),moved=restored,
                width=width,drift=drift,vertices=len(poly),poly=np.resize(poly,(24,2)))


def name(i):
    return TWIN/f'quad{i:02d}.npz'


def main():
    TWIN.mkdir(exist_ok=True)
    with np.load(OUT/'design.npz') as f:
        hom = f['hom']
    low,high,acc,pos = envelope()
    print('continuous bounds',low,high,acc,pos,flush=True)
    assert low>.12 and high<2.6 and acc<21 and pos>0
    for i in range(0,N,10):
        rows = [carrier(seed,hom) for seed in SEEDS[i:i+10]]
        np.savez_compressed(name(i),common=MASK[i:i+10],
                            **{k:np.stack([a[k] for a in rows]) for k in rows[0]})
        print(i+10,flush=True)


if __name__=='__main__':
    main()
