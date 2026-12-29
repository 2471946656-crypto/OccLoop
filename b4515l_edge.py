"""A local time-direction measurement at the entry frame. One scalar per pixel."""
import numpy as np
from b4515i_bank import prefix
from b4515h_policy import read, select_camera
from b4514_evidence import readings
from b4515j_edge import DXY, RADIUS, SPANS, patches, refine, illumination, rate

PARITY=1-2*(np.indices((120,160)).sum(0)%2)
SIGN=np.array([1,-1])


def code(center,hom):
    # Use absolute sensor coordinates. Template phase does not move with the ROI.
    h=np.concatenate([center,np.ones((len(center),2,1))],axis=-1)
    v=np.einsum('ncji,nki->nckj',hom,h)
    pix=np.rint(v[...,:2]/v[...,2:]).astype(int)[...,None,:]+DXY
    return PARITY[pix[...,1],pix[...,0]]


def localize(design,q,r,w):
    """Project expected pattern and data on the same local nuisance complement."""
    y=np.stack([q,r],axis=-1)
    gram=np.einsum('...pi,...pj,...p->...ij',design,design,w)
    rhs=np.einsum('...pi,...pj,...p->...ij',design,y,w)
    coef=np.linalg.solve(gram+np.eye(3)*1.e-8,rhs)
    return y-np.einsum('...pi,...ij->...pj',design,coef)


def combine(q,r,w):
    energy=(w*q*q).sum((-2,-1))
    numerator=(w*q*r).sum((-2,-1))
    power=(w*r*r).sum((-2,-1))/w.sum((-2,-1)).clip(min=1.e-12)
    estimate=(numerator/energy.clip(min=1.e-8)).clip(-3.,4.)
    return estimate.reshape(len(q),16),(energy/(.0004+power)).reshape(len(q),16)


def patch_values(frames,hom,c,b,lag):
    gray,offset,scale,use=patches(frames,hom,c)
    pos=refine(gray,offset,scale,use)
    point=pos+c[:,None,None]
    camera=rate(point,np.sign(lag),abs(lag)/.375)
    light=illumination(gray,offset,use)[:,:,None]
    width=scale[:,None,None]*np.array(SPANS)[None,None,:,None,None,None]
    shape=(len(c),2,4,2,2,2)
    v=offset[:,None,None]-pos.reshape(shape)[...,None,:]
    distance=np.linalg.norm(v,axis=-1).clip(min=1.e-10)
    val=.5+(RADIUS-distance)/width
    mask=(val>0)&(val<1)&use[:,None,None]
    r=light-val
    w=mask/(1+(r/.12)**2)
    j=v/(distance*width)[...,None]
    # Work in each view's own fitted coordinate frame. No subtraction between cameras.
    rel=point-point.mean(axis=3,keepdims=True)
    vel=np.stack([-rel[...,1],rel[...,0]],axis=-1)*b[:,None,None,None,None]
    jump=vel*lag[:,None,None,None,None]*SIGN[None,None,:,None,None]*.5
    q=(j*jump.reshape(shape)[...,None,:]).sum(-1)*code(c,hom)[:,None,None]
    s=np.median(scale,-1)[:,None,None,:,:,None,None]
    design=np.concatenate([j*s,np.ones((*r.shape,1))],axis=-1)
    y=localize(design,q,r,w)
    t,p=combine(y[...,0],y[...,1],w)
    raw,prec=combine(q,r,w)
    return dict(level=t,precision=p,raw=raw,raw_precision=prec,edge=camera)


def instrument(gray,meta,meter):
    """This function takes a chronological prefix of five stereo pairs, never a rig label."""
    n=len(gray)
    if gray.dtype!=np.uint8 or n==0:
        raise ValueError('Need at least one observed prefix')
    image=prefix(gray,meta)
    if meta['width'].shape!=(n,5) or meta['polarity'].shape!=(n,5) or meta['hom'].shape!=(n,2,3,3):
        raise ValueError('Incorrect shapes')
    lag=.375*meta['width'][:,4]*meta['polarity'][:,4]
    if not (abs(lag)>=.007).all():
        raise ValueError('No time-scale information')
    z=read(select_camera(image,np.r_[0:5,4,4,4,4]))
    c=z['center'][:,:5]
    v=c[:,:4,1]-c[:,:4,0]
    phi=np.arctan2(v[...,1],v[...,0])
    step=(np.diff(phi,axis=1)+np.pi/2)%np.pi-np.pi/2
    b=step@np.array([1.2,1.6,1.2])
    parts=[]
    for i in range(0,n,8):
        sl=slice(i,i+8)
        parts.append(patch_values(gray[sl,4],meta['hom'][sl],c[sl,4],b[sl],lag[sl]))
    obs={k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
    g=np.where(b<0,-1.,1.)/np.maximum(.4,abs(b))
    between=np.column_stack([readings(z,meter)[:,4,:8],obs.pop('edge')])*g[:,None]
    obs.update(b=b,between=between)
    if not all(np.isfinite(x).all() for x in obs.values()):
        raise ValueError('Invalid measurement')
    return obs
