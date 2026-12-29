"""Single integrated entry image with Bayer filters and one common modulated light source."""
import numpy as np
from b4514_bank import inverse_points
from b4514_grid import TAPS
from b4515i_bank import bodies

Y,X=np.indices((120,160))
# 0=red, 1=green, 2=blue. Shift the second CFA origin by one column.
FILTER=np.stack([((X+j)&1)+(Y&1) for j in range(2)])
COLOR=1-2*(FILTER==1)
NAMES=['L','W','U']


def config(seed):
    rng=np.random.default_rng([451631,int(seed)])
    cameras=[]
    for _ in range(2):
        ambient=rng.uniform(.05,.20)
        leak=rng.uniform(.025,.12)
        red=rng.uniform(.90,1.10)
        blue=rng.uniform(.88,1.12)
        angle=rng.uniform(-np.pi,np.pi)
        norm=rng.uniform(.04,.12)
        cameras.append([ambient,leak,red,blue,norm*np.cos(angle),norm*np.sin(angle)])
    return np.array(cameras)


def ideal():
    return np.array([[0.,0.,1.,1.,0.,0.]]*2)


def positions(raw,i,law):
    t=raw['width'][i,4]*TAPS[None]/8
    a=bodies(t,law,raw['parameters'][i],np.zeros((2,1)))[0]
    np.testing.assert_array_equal(a[0],a[1])
    return a[0,0]+raw['jitter'][i,4]


def expose(seed,hom,polarity,pos,params,transfer=False,field=None):
    """pos has one row per motion case, then 9 taps, 2 disks and XY.
    All arms see the same color offsets, materials, gain and electronic noise.
    """
    out=np.zeros((3,len(pos),2,120,160),dtype='u1')
    for camera,(h,setting) in enumerate(zip(hom,params,strict=True)):
        d,e,red,blue,ux,uy=setting
        code=COLOR[camera]
        inv=np.linalg.inv(h)
        if field is not None:
            if field.shape!=(2,2,120,160):
                raise ValueError('Additional displacement must be camera by XY by row by column')
            ux,uy=field[camera]+np.array([ux,uy])[:,None,None]
        x,y,area=inverse_points(X-code*ux,Y-code*uy,inv)
        span=np.sqrt(area)*(1.65 if transfer else 1.22)
        lo=pos.min((0,1,2))-.070-span.max()
        hi=pos.max((0,1,2))+.070+span.max()
        a,b=np.nonzero((x>=lo[0])&(x<=hi[0])&(y>=lo[1])&(y<=hi[1]))
        dx=x[a,b]-pos[...,0,None]
        dy=y[a,b]-pos[...,1,None]
        dist=np.min(np.sqrt(dx*dx+dy*dy),axis=2)
        c=np.clip(.5+(.07-dist)/span[a,b],0.,1.)
        if transfer:
            c=c*c*(3-2*c)
        raw=np.rint(c*65535).astype('i8')
        total=40*raw.sum(1)
        moment=9*int(polarity)*(raw*TAPS[None,:,None]).sum(1)
        signal=np.stack([total+moment*(1-d)*(1-2*e)*code[a,b],
                         total+moment*(1-2*camera),total])/(360.*65535.)
        rng=np.random.default_rng([451406,int(seed),4,camera])
        brightness=rng.uniform(120,218) if transfer else rng.uniform(145,202)
        stripe=np.cos(.42*b+.21*a+rng.uniform(0.,2*np.pi))
        energy=brightness*(1+(.25 if transfer else .12)*stripe**5)
        energy*=np.array([red,1.,blue])[FILTER[camera,a,b]]
        noise=rng.normal(0,7.5 if transfer else 4.,(120,160))[a,b]
        values=np.where(signal>0,np.rint(signal*energy+noise),0)
        out[:,:,camera][:,:,a,b]=values.clip(0,255).astype('u1')
    return out
