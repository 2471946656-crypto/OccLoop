"""Render steady-color history without involving a future motion or any choice."""
import numpy as np
from b4514_bank import inverse_points
from b4514_grid import TAPS
from b4515i_bank import bodies
from b4515j_spec import ALL
from b4515m_camera import config,expose,positions,X,Y,COLOR,FILTER
from b4515m_field import strengths,field


def reference(seed,hom,points,params,shift,degraded,slot):
    if slot not in range(4):
        raise ValueError('Steady illumination is for past frames only')
    out=np.zeros((2,120,160),dtype='u1')
    for camera,(h,setting) in enumerate(zip(hom,params,strict=True)):
        _,_,red,blue,u,v=setting
        if shift is not None:
            u,v=shift[camera]+np.array([u,v])[:,None,None]
        x,y,area=inverse_points(X-COLOR[camera]*u,Y-COLOR[camera]*v,np.linalg.inv(h))
        width=np.sqrt(area)*(1.65 if degraded else 1.22)
        low=points.min((0,1))-.070-width.max()
        high=points.max((0,1))+.070+width.max()
        rows,cols=np.nonzero((x>=low[0])&(x<=high[0])&(y>=low[1])&(y<=high[1]))
        dx=x[rows,cols]-points[...,0,None]
        dy=y[rows,cols]-points[...,1,None]
        dist=np.sqrt(np.min(dx*dx+dy*dy,axis=1))
        opacity=np.clip(.5+(.070-dist)/width[rows,cols],0.,1.)
        if degraded:
            opacity=opacity*opacity*(3.-2.*opacity)
        dose=np.rint(opacity*65535).astype('i8').sum(0)/(9.*65535.)
        rng=np.random.default_rng([451406,int(seed),slot,camera])
        brightness=rng.uniform(120,218) if degraded else rng.uniform(145,202)
        stripe=np.cos(.42*cols+.21*rows+rng.uniform(0.,2*np.pi))
        light=brightness*(1+(.25 if degraded else .12)*stripe**5)
        light*=np.array([red,1.,blue])[FILTER[camera,rows,cols]]
        noise=rng.normal(0,7.5 if degraded else 4.,(120,160))[rows,cols]
        result=np.where(dose>0.,np.rint(dose*light+noise),0.)
        out[camera,rows,cols]=result.clip(0,255).astype('u1')
    return out


def frames_before(raw,i,prototype,law='D'):
    """The static offset and spectral response can vary by camera, not frame."""
    seed=int(raw['seed'][i])
    params=config(seed)
    t=ALL[:4,None]+raw['width'][i,:4,None]*TAPS/8
    a=bodies(t,law,raw['parameters'][i],np.zeros((2,4)))[0]
    np.testing.assert_array_equal(a[0],a[1])
    pts=a[0]+raw['jitter'][i,:4,None,None,:]
    return np.stack([reference(seed,raw['hom'][i],z,params,u,law.endswith('T'),k)
                     for k,(z,u) in enumerate(zip(pts,prototype,strict=True))])


def pilot(raw,i):
    seed=int(raw['seed'][i])
    slopes=strengths(seed)
    xy=np.stack([positions(raw,i,law) for law in ['F','D']])
    def entry(u):
        return expose(seed,raw['hom'][i],raw['polarity'][i,4],xy,config(seed),False,u)
    first,second=field('T',slopes),field('T',-slopes)
    histories=np.stack([frames_before(raw,i,[u]*4) for u in (None,first,second)])
    current=np.stack([entry(None),entry(first)])
    return histories,current
