"""B45.17: a causal two-slope memory per camera and contour hypothesis.

Only the five observed stereo pairs and nominal camera metadata cross this
interface. The enrollment frames have steady illumination. The decision
frame may or may not have a color-dependent time code.
"""
import numpy as np
from b4515i_bank import prefix
from b4515h_policy import read,select_camera
from b4514_evidence import readings
from b4515j_edge import DXY,RADIUS,SPANS,patches,refine,illumination,rate
from b4515l_edge import code,combine,SIGN
from b4515m_edge import registration_term
from b4515m_camera import FILTER

SCALE=.003
OPTIONS=['current','entry_fit','last','plug','memory','reversed','commit','profile','paired']
AMPLITUDE=.75
RIDGE=1.e-8


def absolute(c,hom):
    h=np.concatenate([c,np.ones((len(c),2,1))],axis=-1)
    p=np.einsum('ncji,nki->nckj',hom,h)
    return np.rint(p[...,:2]/p[...,2:]).astype(int)[...,None,:]+DXY


def adjust(frames,hom,c):
    gray,offset,_,valid=patches(frames,hom,c)
    xy=absolute(c,hom)
    channel=FILTER[np.arange(2)[None,:,None,None],xy[...,1],xy[...,0]]
    inner=valid&(np.linalg.norm(offset,axis=-1)<.65*RADIUS)
    levels=[]
    for k in range(3):
        good=inner&(channel==k)
        if good.sum((2,3)).min()<2:
            raise ValueError('Insufficient interior pixels')
        levels.append(np.nanmedian(np.where(good,gray,np.nan),axis=(2,3)))
    level=np.stack(levels,-1)
    if not (level>0).all():
        raise ValueError('Channel balance failed')
    gain=level/level[:,:,1:2]
    factor=gain[:,np.arange(2)[:,None,None],FILTER]
    return np.rint(frames/factor).clip(0,255).astype('u1'),gain


def centers(images,meta):
    z=read(select_camera(prefix(images,meta),np.r_[0:5,4,4,4,4]))
    return z,z['center'][:,:5]


def balance(images,meta):
    if (images.dtype!=np.uint8 or images.shape!=(len(images),5,2,120,160) or not len(images)
            or set(meta)!={'width','hom','polarity'} or meta['hom'].shape!=(len(images),2,3,3)
            or meta['width'].shape!=(len(images),5) or meta['polarity'].shape!=(len(images),5)):
        raise ValueError('Need the raw Bayer prefix and nominal camera metadata')
    _,where=centers(images,meta)
    out=[adjust(images[:,j],meta['hom'],where[:,j]) for j in range(5)]
    return tuple(np.stack(x,axis=1) for x in zip(*out))


def projected(design,common,signals,w):
    """Eliminate per-disc center/brightness and a frame-local common color shift."""
    sep=np.zeros((*w.shape,6))
    sep[...,0,:,:3]=design[...,0,:,:]
    sep[...,1,:,3:]=design[...,1,:,:]
    z=np.concatenate([sep,common],axis=-1).reshape(*w.shape[:-2],-1,8)
    y=np.stack(signals,axis=-1).reshape(*w.shape[:-2],-1,len(signals))
    weight=w.reshape(*w.shape[:-2],-1)
    gram=np.einsum('...pi,...pj,...p->...ij',z,z,weight)
    rhs=np.einsum('...pi,...pj,...p->...ij',z,y,weight)
    out=y-z@np.linalg.solve(gram+np.eye(8)*RIDGE,rhs)
    return out.reshape(len(w),16,-1,len(signals)),weight.reshape(len(w),16,-1)


def extract(frames,hom,c,velocity=None,lag=None):
    """Each row refers to intensity, assumed edge width, then view, in that order."""
    gray,offset,scale,use=patches(frames,hom,c)
    pos=refine(gray,offset,scale,use)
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
    s=np.median(scale,-1)[:,None,None,:,:,None,None]
    design=np.concatenate([j*s,np.ones((*r.shape,1))],axis=-1)
    d=registration_term(hom,offset+c[:,None,:,None])
    checker=code(c,hom)[:,None,None]
    common=np.einsum('nascdpi,ncdpij->nascdpj',j,d)*checker[...,None]
    uv=(absolute(c,hom)-np.array([79.5,59.5]))*SCALE
    uv*=SIGN[None,:,None,None,None]
    # Pixel shifts proportional to radius and to a 90-degree rotation of radius.
    x,y=uv[...,0][:,None,None],uv[...,1][:,None,None]
    a=common[...,0]*x+common[...,1]*y
    b=common[...,1]*x-common[...,0]*y
    signals=[a,b,r]
    out={}
    if velocity is not None:
        point=pos+c[:,None,None]
        rel=point-point.mean(axis=3,keepdims=True)
        delta=np.stack([-rel[...,1],rel[...,0]],axis=-1)*velocity[:,None,None,None,None]
        jump=delta*lag[:,None,None,None,None]*SIGN[None,None,:,None,None]*.5
        q=(j*jump.reshape(shape)[...,None,:]).sum(-1)*checker
        signals.append(q)
        out['edge']=rate(point,np.sign(lag),abs(lag)/.375)
        out['raw'],out['raw_precision']=combine(q,r,w)
    z,weights=projected(design,common,signals,w)
    # Three or four projected columns per pixel. A and b are sufficient for the next frame.
    block=np.einsum('napj,napk,nap->najk',z,z,weights)
    out.update(H=block[...,:2,:2],z=block[...,:2,2])
    if velocity is not None:
        out.update(g=block[...,:2,3],h=block[...,3,3],u=block[...,2,3],
                   var=.0004+block[...,2,2]/weights.sum(-1).clip(min=1.e-12))
    return out


def batch(frames,hom,c,b=None,lag=None):
    parts=[]
    for i in range(0,len(c),8):
        sl=slice(i,i+8)
        extra=() if b is None else (b[sl],lag[sl])
        parts.append(extract(frames[sl],hom[sl],c[sl],*extra))
    return {k:np.concatenate([d[k] for d in parts]) for k in parts[0]}


def update(state,observation):
    """Add one previous white-light exposure. Five numbers per view and hypothesis."""
    h=observation['H']
    numbers=np.concatenate([h[...,0,:],h[...,1,1,None],observation['z']],axis=-1)
    return numbers if state is None else state+numbers


def prior(state):
    H=state[...,[0,1,1,2]].reshape(*state.shape[:-1],2,2)
    return H,state[...,3:]


def solve(a,b):
    return np.linalg.solve(a+np.eye(2)*RIDGE,b[...,None])[...,0]


def inner(a,b):
    return (a*b).sum(-1)


def readings_at_entry(e,state,recent,diagnostic=None):
    H,z,g,h,u=(e[k] for k in ('H','z','g','h','u'))
    hist,v=prior(state)
    def report(cross,energy):
        return dict(level=(cross/energy.clip(min=1.e-8)).clip(-3.,4.),
                    precision=energy.clip(min=0.)/e['var'])
    def joined(gram,rhs):
        scale=solve(H+gram,g)
        return report(u-inner(scale,z+rhs),h-inner(scale,g))
    # Plug-in calibration propagates its own noise but treats the fitted displacement as fixed.
    point=u-inner(g,solve(hist,v))
    noise=inner(g,solve(hist,g)).clip(min=0.)
    plug=dict(level=(point/h.clip(min=1.e-8)).clip(-3.,4.),
              precision=h*h/(h+noise).clip(min=1.e-8)/e['var'])
    # Is the estimated field still valid? Its sign is fitted separately for
    # a stopped and a moving object, using exactly the same history for each.
    inv=solve(H+hist,g)
    energy=h-inner(g,inv)
    linear=u-inner(z,inv)
    x=solve(H+hist,v)
    c0=inner(z,x)
    c1=c0-AMPLITUDE*inner(g,x)
    commit=report(linear-np.where(c0+c1<0.,-1.,1.)*inner(g,x),energy)
    profile=report(linear+(np.abs(c1)-np.abs(c0))/AMPLITUDE,energy)
    def common_direction(c):
        # Each contour gives two simultaneous views. Fit one sign per hypothesis.
        s=(c/e['var']).reshape(len(c),8,2).sum(-1)
        return np.where(s<0.,-1.,1.).repeat(2,axis=-1)
    signed=common_direction(c1)*c1-common_direction(c0)*c0
    paired=report(linear+signed/AMPLITUDE,energy)
    if diagnostic is not None:
        # A read-only record. Axes: group, proposed motion, contour, left/right/shared.
        def decisions(c):
            per=np.where(c<0,-1,1).reshape(-1,8,2)
            joint=common_direction(c)[:,::2,None]
            return np.concatenate([per,joint],-1)
        diagnostic['calibration_sign']=np.stack([decisions(c0),decisions(c1)],axis=1).astype('i1')
    return dict(current=report(u,h),entry_fit=joined(0.,0.),last=joined(*prior(recent)),
                plug=plug,memory=joined(hist,v),reversed=joined(hist,-v),
                commit=commit,profile=profile,paired=paired)


def enrollment(balanced,meta):
    """Process the first four measurements without seeing the decision frame."""
    if balanced.shape!=(len(balanced),4,2,120,160):
        raise ValueError('Expected four earlier raw pairs after per-frame balance')
    history=None
    fill=np.array([0,1,2,3,3])
    info={k:v if k=='hom' else v[:,fill] for k,v in meta.items()}
    _,c=centers(balanced[:,fill],info)
    v=c[:,:4,1]-c[:,:4,0]
    phi=np.arctan2(v[...,1],v[...,0])
    step=(np.diff(phi,axis=1)+np.pi/2)%np.pi-np.pi/2
    b=step@np.array([1.2,1.6,1.2])
    for j in range(4):
        o=batch(balanced[:,j],meta['hom'],c[:,j])
        history=update(history,o)
    return dict(history=history,latest=update(None,o),b=b)


def decision(balanced,meta,meter,prepared,diagnostic=None):
    """Consume a single prefix and its history. Only one prescribed code is observed."""
    z,c=centers(balanced,meta)
    b=prepared['b']
    lag=.375*meta['width'][:,4]*meta['polarity'][:,4]
    if not (abs(lag)>=.007).all():
        raise ValueError('Missing exposure time or cue orientation')
    e=batch(balanced[:,4],meta['hom'],c[:,4],b,lag)
    factor=np.where(b<0,-1.,1.)/np.maximum(.4,abs(b))
    between=np.column_stack([readings(z,meter)[:,4,:8],e['edge']])*factor[:,None]
    values=readings_at_entry(e,prepared['history'],prepared['latest'],diagnostic)
    assert list(values)==OPTIONS
    for d in values.values():
        d.update(raw=e['raw'],raw_precision=e['raw_precision'],b=b,between=between)
        if not all(np.isfinite(x).all() for x in d.values()):
            raise ValueError('Invalid memory')
    return values


def observe(balanced,meta,meter,diagnostic=None):
    info={k:v if k=='hom' else v[:,:4] for k,v in meta.items()}
    s=enrollment(balanced[:,:4],info)
    return decision(balanced,meta,meter,s,diagnostic),s['history']
