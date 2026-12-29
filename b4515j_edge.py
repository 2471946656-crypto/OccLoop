"""Single-image silhouette offsets from calibrated stereo. No other clock or hidden geometry."""
import numpy as np
from b4515h_policy import read, select_camera
from b4515i_bank import prefix
from b4515j_spec import SPANS

RADIUS=.070
DXY=np.stack(np.meshgrid(np.arange(-8,9),np.arange(-8,9)),axis=-1).reshape(289,2)


def patches(frames,hom,center):
    """Nearest-center partition, with one 17 × 17 neighborhood per physical disc and camera."""
    n=len(frames)
    if frames.shape!=(n,2,120,160) or hom.shape!=(n,2,3,3) or center.shape!=(n,2,2):
        raise ValueError('Entry frame, calibration and measured centers only')
    homogeneous=np.concatenate([center,np.ones((n,2,1))],axis=2)
    points=np.einsum('ncji,nki->nckj',hom,homogeneous)
    pixels=np.rint(points[...,:2]/points[...,2:]).astype(int)[...,None,:]+DXY
    x,y=pixels[...,0],pixels[...,1]
    if not (((x>=0)&(x<160)&(y>=0)&(y<120)).all()):
        raise ValueError('Missing support')
    gray=frames[np.arange(n)[:,None,None,None],np.arange(2)[None,:,None,None],y,x].astype(float)
    inv=np.linalg.inv(hom)
    a=np.concatenate([pixels,np.ones((*x.shape,1))],axis=-1)
    z=np.einsum('ncji,nckpi->nckpj',inv,a)
    xy=z[...,:2]/z[...,2:]
    scale=np.sqrt(abs(np.linalg.det(inv)[:,:,None,None]/z[...,2]**3))
    p=xy-center[:,None,:,None,:]
    q=xy-center[:,None,::-1,None,:]
    r2=np.sum(p*p,-1)
    use=r2<=np.sum(q*q,-1)
    return gray,p,scale,use


def illumination(gray,offset,use):
    """A robust camera level and a per-disc linear approximation to local shading."""
    interior=use&(np.sum(offset**2,-1)<(.65*RADIUS)**2)
    if not (interior.sum(-1)>=3).all():
        raise ValueError('Insufficient interior pixels')
    avg=np.nanmedian(np.where(interior,gray,np.nan),axis=(2,3))
    if not (avg>1.).all():
        raise ValueError('Invalid interior')
    val=gray/avg[:,:,None,None]
    design=np.concatenate([np.ones((*gray.shape,1)),offset/RADIUS],-1)
    mat=np.einsum('...pi,...pj,...p->...ij',design,design,interior)+np.diag([1.,3.,3.])
    rhs=np.einsum('...pi,...p->...i',design,(val-1.)*interior)
    coeff=np.linalg.solve(mat,rhs[...,None])[...,0]
    factor=1+np.einsum('...pi,...i->...p',design,coeff).clip(-.30,.30)
    return np.stack([val,val/factor],axis=1)


def refine(gray,offset,scale,use):
    """Four damped Gauss-Newton steps on the partially covered pixel band."""
    measured=illumination(gray,offset,use)[:,:,None]
    width=scale[:,None,None]*np.array(SPANS)[None,None,:,None,None,None]
    center=np.zeros((len(gray),2,len(SPANS),2,2,2))
    step_cap=.25*np.median(scale,axis=-1)[:,None,None,:,:,None]
    for _ in range(4):
        q=offset[:,None,None]-center[...,None,:]
        dist=np.linalg.norm(q,axis=-1).clip(min=1.e-10)
        val=.5+(RADIUS-dist)/width
        mask=(val>0)&(val<1)&use[:,None,None]
        if not (mask.sum(-1)>=3).all():
            raise ValueError('Insufficient boundary evidence')
        residual=measured-val
        weight=mask/(1+(residual/.12)**2)
        j=q/(dist*width)[...,None]
        normal=np.einsum('...pi,...pj,...p->...ij',j,j,weight)+np.eye(2)*1.e-3
        rhs=np.einsum('...pi,...p->...i',j,residual*weight)
        step=np.linalg.solve(normal,rhs[...,None])[...,0]
        norm=np.linalg.norm(step,axis=-1,keepdims=True).clip(min=1.e-12)
        center+=step*np.minimum(1.,step_cap/norm)
    return center.reshape(len(gray),8,2,2,2)


def rate(positions,polarity,width):
    vector=positions[:,:,:,1]-positions[:,:,:,0]
    a,b=vector[:,:,0],vector[:,:,1]
    signed=np.arctan2(b[...,0]*a[...,1]-b[...,1]*a[...,0],np.sum(a*b,-1))
    return (signed*polarity[:,None]/(.375*width[:,None])).clip(-2.,2.)


def measure(frames,meta):
    """Five stereo frames in chronological order. Compute edge cues only at entry."""
    if set(meta)!={'hom','polarity','width'} or frames.shape[1:]!=(5,2,120,160):
        raise ValueError('Only observed prefix allowed')
    if meta['width'].shape!=(len(frames),5) or meta['polarity'].shape!=(len(frames),5):
        raise ValueError('Unexpected metadata')
    cam=prefix(frames,meta)
    center=read(select_camera(cam,np.r_[0:5,4,4,4,4]))['center'][:,4]
    if not np.isfinite(center).all():
        raise ValueError('Missing measured center')
    result=[]
    for j in range(0,len(frames),8):
        k=slice(j,j+8)
        raw=patches(frames[k,4],meta['hom'][k],center[k])
        result.append(refine(*raw)+center[k,None,None])
    positions=np.concatenate(result)
    angular=rate(positions,meta['polarity'][:,4],meta['width'][:,4])
    assert np.isfinite(angular).all() and angular.shape==(len(frames),8)
    return angular,positions
