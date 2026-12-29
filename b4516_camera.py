"""V003 finite exposures with one unknown segment of spurious measurements."""
import numpy as np
from b41_bank import setup
from b4514_bank import inverse_points
from b4516_spec import GRID,TIME,LENGTHS

TAPS=np.arange(-4,5)
ALL_Y,ALL_X=np.indices((120,160))
HALF=20


def settings(seed,base):
    """One rig per group. Noise and brightness streams depend on absolute time and camera."""
    seed=int(seed)
    rng=np.random.default_rng([4516111,seed])
    r=rng.uniform(.090,.093)
    a=rng.uniform(-np.pi,np.pi)
    first,direction=rng.choice([-1,1],2)
    mid=rng.uniform(-.048,.048,2)
    phase=rng.uniform(-np.pi,np.pi,2)
    freq=rng.uniform(1.65,2.30)
    speed=rng.uniform(1.48,1.68)
    turn=rng.uniform(.26,1.74)
    bad=rng.uniform(.22,1.78)
    jump=rng.choice([-1.,1.])*rng.uniform(.6,1.4)
    params=np.array([r,a,first,direction,*mid,*phase,freq,speed,turn,bad,jump])
    sensor=np.random.default_rng([4516112,seed])
    width=sensor.uniform(.020,.022,len(GRID))
    polarity=sensor.choice([-1,1],len(GRID)).astype('i1')
    xy=sensor.uniform(-1.,1.,(len(GRID),2))*.004
    h,_=setup(seed,2,True,base)
    return dict(seed=seed,hom=h,width=width,polarity=polarity,shift=xy,params=params)


def profile(t,left,right):
    """C1 ramp from zero to one, with 8 ms acceleration and deceleration."""
    a=.008
    x=np.clip(t-left,0.,right-left)
    end=right-left
    core=np.where(x<=a,x**2/(2*a),np.where(x<=end-a,x-a/2,end-a-(end-x)**2/(2*a)))
    return np.where(t<=left,0.,np.where(t>=right,1.,core/(end-a)))


def trajectory(law,row):
    r,theta,first,direction,cx,cy,p1,p2,freq,speed,turn,when,delta=row['params']
    world=np.array([first,-first])[:,None,None]
    t=TIME*GRID[:,None]+row['width'][:,None]*TAPS/8
    positive=world>0
    on=np.broadcast_to((t[:,4]>0)&(t[:,4]<2),(2,len(GRID)))
    if law in ('K','E','L'):
        start,stop,bias,bad1,bad2={
            'K':(.012,1.988,0.,.660,1.345),
            'E':(.582,1.418,.090,.855,1.145),
            'L':(.012,1.988,0.,.625,1.375)
        }[law]
        assert (np.pi/2-2*bias)/(stop-start-.008)<=1.7
        frac=profile(t,start,stop)
        physical=bias+(np.pi/2-2*bias)*frac
        angle=theta+direction*world*physical
        roll=direction*world*bias*(2*frac-1)
        tau=np.where(positive,bad1,bad2)
        actual=angle+roll
        # Canonicalize equal unordered endpoint images before trigonometric evaluation.
        apparent=np.where(frac==1,theta+direction*np.pi/2,np.where(frac==0,theta,actual))
        decoy=apparent[::-1]
    elif law in ('S','R'):
        if law=='S':
            motion=(.72*speed/freq)*(np.sin(freq*t+p1)-np.sin(p1))+.26*speed*t
        else:
            # Velocity +speed up to turn-.06, then a linear reversal over .12 seconds.
            u=t-turn+.06
            ramp=np.where(u<=0.,0.,np.where(u<=.12,u*u/.12,2*u-.12))
            motion=speed*(t-ramp)
        angle=theta+direction*world*motion
        roll=np.broadcast_to(.055*np.sin(3.65*t+p2)+.025*np.sin(7.90*t+p1),angle.shape)
        apparent=angle+roll
        tau=np.full((2,1,1),when)
        decoy=apparent+delta
    else:
        raise ValueError(law)
    # A full drop-in replacement is possible if a fault touches the exposure.
    affected=on&(np.abs(TIME*GRID-tau[...,0])<=(LENGTHS[law]+row['width'])/2+1.e-12)
    measured=np.where(affected[...,None],decoy,apparent)
    assert not affected[:,GRID<=0].any() and not affected[:,-1].any()
    return dict(angle=angle,roll=roll,fault=affected,apparent=measured)


def area(h,c):
    """Archive one 40x40 rectangle per view. Prove the omitted pixels have zero signal."""
    t=h@np.r_[c,1.]
    x0,y0=np.rint(t[:2]/t[2]).astype(int)-HALF
    x,y,area=inverse_points(ALL_X,ALL_Y,np.linalg.inv(h))
    width=np.sqrt(area)
    box=(ALL_X>=x0)&(ALL_X<x0+2*HALF)&(ALL_Y>=y0)&(ALL_Y<y0+2*HALF)
    # Every center lies within .093 + sqrt(2)*.004 of the nominal pivot.
    lim=.093+np.sqrt(2)*.004+.070+.5*1.65*width
    assert box.sum()==(2*HALF)**2
    assert (np.hypot(x[~box]-c[0],y[~box]-c[1])>lim[~box]).all()
    valid=box&(np.hypot(x-c[0],y-c[1])<=lim)
    ii,jj=np.nonzero(valid)
    return (x0,y0),(ii,jj),x[valid]-c[0],y[valid]-c[1],width[valid]


def view(row,sensed,j):
    """Project all competing poses with one fixed calibration and one noise field per tick."""
    h=row['hom'][j]
    c=row['params'][4:6]
    radius=row['params'][0]
    pos,(yy,xx),x,y,scale=area(h,c)
    n=len(GRID)
    # axes: time, world, in-exposure sample, pixel
    phase=sensed.transpose(1,0,2)[...,None]
    u=x-row['shift'][:,0,None]
    v=y-row['shift'][:,1,None]
    b=u[:,None,None,:]*np.cos(phase)+v[:,None,None,:]*np.sin(phase)
    d2=(u*u+v*v+radius*radius)[:,None,None,:]-2*radius*np.abs(b)
    value=(.07-np.sqrt(np.maximum(0.,d2)))/scale
    grid=np.empty((n,2,2,2,len(x)),dtype='u1')
    for level in (0,1):
        a=np.clip(.5+value/[1.22,1.65][level],0.,1.)
        if level:
            a=a*a*(3.-2*a)
        q=np.rint(a*65535).astype('i8')
        uniform=40*q.sum(2)
        moment=9*(q*TAPS[None,None,:,None]).sum(2)
        tilted=uniform+moment*row['polarity'][:,None,None]*(1-2*j)
        light=np.stack([uniform,tilted],2)/(360*65535.)
        for i,tick in enumerate(GRID):
            rng=np.random.default_rng([4516113,int(row['seed']),int(tick+200),j])
            gain=rng.uniform(120,218) if level else rng.uniform(145,202)
            shade=np.cos(.42*xx+.21*yy+rng.uniform(0,2*np.pi))
            gain=gain*(1+(.25 if level else .12)*shade**5)
            noise=rng.normal(0,7.5 if level else 4.,(120,160))[yy,xx]
            z=np.where(light[i]>0,np.rint(light[i]*gain+noise),0)
            grid[i,:,level]=z.clip(0,255).astype('u1')
    # Store the second exposure as a reversible byte difference in the observation archive.
    grid[:,:,:,1]-=grid[:,:,:,0]
    out=np.zeros((n,2,2,2,2*HALF,2*HALF),dtype='u1')
    out[...,yy-pos[1],xx-pos[0]]=grid
    return np.array(pos,'i2'),out


def capture(law,seed,hom):
    row=settings(seed,hom)
    track=trajectory(law,row)
    poses=track['apparent']
    origin,images=zip(*(view(row,poses,j) for j in (0,1)))
    # World, optical stress, exposure type, time, camera, row and column
    pixels=np.stack(images,axis=4).transpose(1,2,3,0,4,5,6)
    return dict(**row,origin=np.stack(origin),values=pixels)
