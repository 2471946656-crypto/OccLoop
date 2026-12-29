"""Eleven 2 ms shutter bins. Integrate partial interference within every bin."""
import numpy as np
from b41_bank import setup
from b4516_camera import profile,area,HALF
from b4516b_spec import GRID,WIDTH,BURST

TAPS=np.arange(-5,6)
CENTERS=GRID*5000
BIN=2000
BINS=TAPS*BIN
EVEN=130+3*TAPS*TAPS
ODD=33*TAPS
assert EVEN.sum()==1760 and (EVEN>abs(ODD)).all() and (BINS*ODD).sum()/1760==4125


def settings(seed,base):
    seed=int(seed)
    g=np.random.default_rng([4516211,seed])
    radius=g.uniform(.090,.093)
    anchor=g.uniform(-np.pi,np.pi)
    order,orient=g.choice([-1,1],2)
    pivot=g.uniform(-.048,.048,2)
    phase=g.uniform(-np.pi,np.pi,2)
    freq=g.uniform(1.65,2.30)
    speed=g.uniform(1.48,1.68)
    reversal=g.uniform(.26,1.74)
    trouble=g.integers(220000,1780001)
    drift=g.choice([-1,1])*g.uniform(.60,1.40)
    params=np.array([radius,anchor,order,orient,*pivot,*phase,freq,speed,reversal,trouble,drift])
    sensor=np.random.default_rng([4516212,seed])
    jitter=sensor.integers(-8000,8001,len(GRID))
    polarity=sensor.choice([-1,1],len(GRID)).astype('i1')
    shift=sensor.uniform(-.004,.004,(len(GRID),2))
    h,_=setup(seed,2,True,base)
    return dict(seed=seed,hom=h,params=params,jitter=jitter,polarity=polarity,shift=shift)


def trajectory(law,row):
    r,a,order,s,cx,cy,p,q,f,v,turn,trouble,delta=row['params']
    world=order*np.array([1.,-1.])[:,None,None]
    if law in 'SR':
        jitter=row['jitter']
        fault=np.full((2,1,1),int(trouble))
    elif law in 'JPYZ':
        late=law in 'YZ'
        amplitude=10000 if late else 8000
        # One shared distortion across schedules and cameras. The old and
        # shifted triggers are both compressed in the first cluster.
        jitter=np.isin(GRID,[96,100]).astype(int)-np.isin(GRID,[124,125]).astype(int)
        jitter*=amplitude
        fault=np.where(world>0,550000 if late else 562500,760000 if late else 750000)
    else:
        raise ValueError(law)
    time=CENTERS+jitter
    us=time[:,None]+BINS
    t=us*1.e-6
    if law in 'SR':
        if law=='S':
            advance=.72*v*(np.sin(f*t+p)-np.sin(p))/f+.26*v*t
        else:
            x=t-turn+.06
            w=np.where(x<0,0,np.where(x>.12,2*x-.12,x*x/.12))
            advance=v*(t-w)
        actual=a+s*world*advance
        normal=actual+.055*np.sin(3.65*t+q)+.025*np.sin(7.90*t+p)
        decoy=normal+delta
    else:
        step=profile(t,.012,1.224)
        actual=a+s*world*(np.pi/2)*step
        normal=np.where(step==1,a+s*np.pi/2,actual)
        decoy=normal[::-1]
    lower=us-BIN//2
    upper=us+BIN//2
    begin=fault-BURST//2
    end=fault+BURST//2
    fraction=(np.minimum(end,upper)-np.maximum(begin,lower)).clip(min=0)
    contact=(lower[:,0]<=end[...,0])&(upper[:,-1]>=begin[...,0])
    assert not contact[:,GRID<=0].any() and not contact[:,-1].any()
    if law in 'JY':
        portion=np.broadcast_to(contact[...,None],fraction.shape).astype(int)*BIN
    else:
        portion=fraction
    assert (fraction.sum(-1)<=WIDTH).all()
    return dict(time=time,axis=actual[...,5],normal=normal,decoy=decoy,
                affected=contact,fraction=fraction,portion=portion)


def brightness(phases,radius,x,y,scale):
    phase=phases.transpose(1,0,2)[...,None]
    u=x[:,None,None]
    v=y[:,None,None]
    prod=u*np.cos(phase)+v*np.sin(phase)
    d2=(x*x+y*y+radius*radius)[:,None,None,:]-2*radius*abs(prod)
    return (.07-np.sqrt(np.maximum(d2,0.)))/scale


def view(row,track,camera):
    h=row['hom'][camera]
    c=row['params'][4:6]
    r=row['params'][0]
    (col,line),(iy,ix),u,v,scale=area(h,c)
    shifts=row['shift']
    x=u-shifts[:,0,None]
    y=v-shifts[:,1,None]
    good=brightness(track['normal'],r,x,y,scale)
    bad=brightness(track['decoy'],r,x,y,scale)
    portion=track['portion'].transpose(1,0,2)[...,None]
    n=len(GRID)
    m=np.empty((n,2,2,2,len(ix)),dtype='u1')
    for optic,k in enumerate([1.22,1.65]):
        def quantize(value):
            o=np.clip(.5+value/k,0.,1.)
            if optic:
                o=o*o*(3-2*o)
            return np.rint(65535*o).astype('i8')
        charge=quantize(good)*(BIN-portion)+quantize(bad)*portion
        c0=(charge*EVEN[None,None,:,None]).sum(2)
        delta=(charge*ODD[None,None,:,None]).sum(2)
        w=c0+(1-2*camera)*row['polarity'][:,None,None]*delta
        light=np.stack([c0,w],2)/(BIN*1760*65535.)
        for j,tick in enumerate(GRID):
            rng=np.random.default_rng([4516213,int(row['seed']),int(tick)+50,camera])
            gain=rng.uniform(120,218) if optic else rng.uniform(145,202)
            shade=np.cos(.42*ix+.21*iy+rng.uniform(0,2*np.pi))
            gain=gain*(1+(.25 if optic else .12)*shade**5)
            noise=rng.normal(0,7.5 if optic else 4.,(120,160))[iy,ix]
            raw=np.where(light[j]>0,np.rint(light[j]*gain+noise),0)
            m[j,:,optic]=raw.clip(0,255).astype('u1')
    m[:,:,:,1]-=m[:,:,:,0]
    out=np.zeros((n,2,2,2,2*HALF,2*HALF),dtype='u1')
    out[...,iy-line,ix-col]=m
    return np.array([col,line],'i2'),out


def capture(law,seed,base):
    row=settings(seed,base)
    track=trajectory(law,row)
    origin,frames=zip(*(view(row,track,j) for j in (0,1)))
    return dict(**row,origin=np.stack(origin),values=np.stack(frames,axis=4).transpose(1,2,3,0,4,5,6))
