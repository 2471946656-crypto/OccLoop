"""Use spatially shared chromatic misregistration as a nuisance variable. No true gains or offsets."""
import numpy as np
from b4515i_bank import prefix
from b4515h_policy import read,select_camera
from b4514_evidence import readings
from b4515j_edge import DXY,RADIUS,SPANS,patches,refine,illumination,rate
from b4515l_edge import code,combine,SIGN
from b4515m_camera import FILTER


def registration_term(h,xy):
    """Derivative of a planar inverse projective map with respect to the sensor axes."""
    inv=np.linalg.inv(h)
    depth=(xy*h[:,:,None,None,2,:2]).sum(-1)+h[:,:,None,None,2,2]
    d=inv[:,:,None,None,:2,:2]-xy[...,None]*inv[:,:,None,None,None,2,:2]
    return depth[...,None,None]*d


def correct(gray,meta):
    x=gray.copy()
    p=prefix(gray,meta)
    z=read(select_camera(p,np.r_[0:5,4,4,4,4]))
    c=z['center'][:,4]
    hom=meta['hom']
    measured,offset,_,valid=patches(gray[:,4],hom,c)
    h=np.concatenate([c,np.ones((len(c),2,1))],axis=-1)
    v=np.einsum('ncji,nki->nckj',hom,h)
    xy=np.rint(v[...,:2]/v[...,2:]).astype(int)[...,None,:]+DXY
    channel=FILTER[np.arange(2)[None,:,None,None],xy[...,1],xy[...,0]]
    inner=valid&(np.linalg.norm(offset,axis=-1)<.65*RADIUS)
    estimates=[]
    for j in range(3):
        ok=inner&(channel==j)
        if ok.sum((2,3)).min()<2:
            raise ValueError('Lack of interior color samples')
        estimates.append(np.nanmedian(np.where(ok,measured,np.nan),axis=(2,3)))
    level=np.stack(estimates,-1)
    if not (level>0).all():
        raise ValueError('Degenerate channel')
    gain=level/level[:,:,1:2]
    factor=gain[:,np.arange(2)[:,None,None],FILTER]
    x[:,4]=np.rint(gray[:,4]/factor).clip(0,255).astype('u1')
    return x,gain


def orthogonal(z,q,r,w):
    y=np.stack([q,r],axis=-1)
    gram=np.einsum('...pi,...pj,...p->...ij',z,z,w)
    rhs=np.einsum('...pi,...pj,...p->...ij',z,y,w)
    coef=np.linalg.solve(gram+np.eye(z.shape[-1])*1.e-8,rhs)
    return y-np.einsum('...pi,...ij->...pj',z,coef)


def project(design,common,q,r,w):
    sep=np.zeros((*q.shape,6))
    sep[...,0,:,:3]=design[...,0,:,:]
    sep[...,1,:,3:]=design[...,1,:,:]
    block=np.concatenate([sep,common],axis=-1).reshape(*q.shape[:-2],-1,8)
    flat=[v.reshape(*q.shape[:-2],-1) for v in (q,r,w)]
    return orthogonal(block,*flat).reshape(*q.shape,2)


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
    d=registration_term(hom,offset+c[:,None,:,None])
    common=np.einsum('nascdpi,ncdpij->nascdpj',j,d)*code(c,hom)[:,None,None,...,None]
    y=project(design,common,q,r,w)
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
