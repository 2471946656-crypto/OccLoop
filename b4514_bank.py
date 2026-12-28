"""B45.14. Continuous mirror trajectories and integrated stereo sensor arms."""
import argparse
import numpy as np
from b4513_bank import setup, sample, unit, ramp, location, bounds
from b4514_grid import (ROOT, H, W, N, TIMES, TAPS, D, V, A, OMEGA, SLEW, SPLITS,
                        pack, weights, file, shards, npz)


def mirror(g,transfer):
    d = .012 if transfer else .022
    r = g.uniform(.090,.098)
    phase = g.uniform(-np.pi,np.pi)
    center = g.uniform(-.055,.055,2)
    # A stationary prefix ends with a signed rotation that returns to angle zero.
    length = .75-2*d
    q = np.hypot(.75,length)-.75
    v = g.uniform(.915,.93) if transfer else g.uniform(.88,.886)
    k = g.uniform(2.70,2.95) if transfer else g.uniform(3.155,3.19)
    peak = v+.2*k
    turn = d+(length-q)/2
    phi1 = .25*v+.2*k*(.15-d)
    phi2 = .5*v+.2*k*(.4-d)
    final = (phi2+.75*peak-np.pi/2)/(.375*length)
    segments = [(d,turn,-v/q),(turn,.75-d,v/q),(.75+d,.95+d,k),(1.25+d,2-d,-final)]
    def theta(t):
        value = np.zeros_like(t,dtype=float)
        for left,right,alpha in segments:
            h = np.clip(t-left,0.,right-left)
            value += alpha*h*(t-left-.5*h)
        return value
    np.testing.assert_allclose(theta(TIMES)[5:],[0,phi1,phi2,np.pi/2],rtol=0,atol=2.e-15)
    slew = max(abs(v/q),k,abs(final))
    if not 0<peak-final*length<peak:
        raise ValueError('Unverified exit rate')
    envelope = [r*peak,2*r,r*np.hypot(slew,peak**2),peak,slew]
    # Randomize the incident with the negative rotation. No cue via slot number.
    signs = np.array([1.,-1.])*g.choice([-1.,1.])
    rotation = np.zeros((2,9))
    for i,sign in enumerate(signs):
        j = 6 if sign>0 else 7
        rotation[i,j] = -2*sign*(phi1 if j==6 else phi2)
    if g.integers(2):
        # Reverse the assignment of slots to signs for the entire carrier.
        rotation = -rotation[::-1].copy()
    def point(t,error):
        x = phase+signs[:,None,None]*theta(t)+error[:,:,None]
        z = r*unit(x)
        return center+np.stack([z,-z],axis=-2)
    params = [d,r,phase,*center,v,k,final,*signs]
    return point,rotation,envelope,params


def ordinary(seed,law,slot,g):
    p = sample(seed,law if law not in 'JL' else 'R')
    rotation = np.zeros((1,9))
    if slot:
        rotation[0,4+slot] = g.choice([-1.,1.])*g.uniform(.60,1.40)
    if law in 'JL':
        if law=='L':
            p.update(radius=.094,drift=np.zeros(2),speed=.094*1.69,turn=0.,half=.004)
            outgoing = p['speed']
        else:
            p.update(turn=g.uniform(.04,1.83),half=g.uniform(.045,.115))
            outgoing = g.uniform(.055,.135)
        r,v = p['radius'],p['speed']
        a = (v+outgoing)/(2*p['half'])
        envelope = [v+np.linalg.norm(p['drift']),2*r,np.hypot(a,v*v/r),v/r,a/r]
        def point(t,error):
            z = (v*t-(v+outgoing)*ramp(t-p['turn'],p['half']))/r
            rel = r*unit(p['phase']+p['sign']*z+error[0,:,None])
            mid = p['center']+t[...,None]*p['drift']
            return (mid[...,None,:]+np.stack([rel,-rel],axis=-2))[None]
    else:
        envelope = bounds(p,law)
        outgoing = p['speed']
        def point(t,error):
            return location(p,law,t,error[0,:,None])[None]
    params = [p[key] for key in ('radius','phase','speed','approach','sign','turn','half',
                                  'aspect','weight','freq','offset','orbit')]
    return point,rotation,envelope,[*params,*p['center'],*p['drift'],outgoing]


def sample_motion(seed,law,slot):
    g = np.random.default_rng([451404,seed])
    challenge = law in 'TQ'
    if challenge!=(slot==-1) or slot not in (-1,0,1,2,3):
        raise ValueError('Bad corruption assignment')
    f,rotation,bound,param = mirror(g,law=='Q') if challenge else ordinary(seed,law,slot,g)
    speed,gap,acc,omega,slew = bound
    if speed>V or gap<D or omega>OMEGA or (acc<=A and slew<=SLEW)!=(law not in 'SJL'):
        raise ValueError('Unexpected envelope')
    size = abs(rotation[rotation!=0])
    if not np.all((size>=.60)&(size<=1.40)):
        raise ValueError('Rotation outside protocol')
    sensor = np.random.default_rng([451405,seed])
    width = sensor.uniform(.020,.024 if law=='Q' else .044,9)
    jitter = sensor.uniform(.003,.012,(9,1))*unit(sensor.uniform(-np.pi,np.pi,9))
    polarity = sensor.choice([-1,1],9)
    time = TIMES[:,None]+width[:,None]*TAPS/8
    genuine = f(time,np.zeros_like(rotation))
    sensed = f(time,rotation)+jitter[None,:,None,None]
    if challenge:
        other = sensed[1,:,::-1].copy()
        other[-1] = other[-1,:,::-1]
        np.testing.assert_allclose(sensed[0],other,rtol=0,atol=1.e-15)
    axis = genuine[...,1,:]-genuine[...,0,:]
    left,right = axis[:,:,0],axis[:,:,-1]
    target = np.arctan2(left[...,0]*right[...,1]-left[...,1]*right[...,0],
                       (left*right).sum(-1))/width
    return dict(actual=genuine[:,:,4],rotation=rotation,envelope=bound,parameters=param,
                target=target,
                width=width,jitter=jitter,polarity=polarity),sensed


def inverse_points(x,y,inv):
    z = x*inv[2,0]+y*inv[2,1]+inv[2,2]
    a = (x*inv[0,0]+y*inv[0,1]+inv[0,2])/z
    b = (x*inv[1,0]+y*inv[1,1]+inv[1,2])/z
    area = abs(np.linalg.det(inv))/np.abs(z)**3
    return a,b,area


def integrate(seed,hom,sensed,polarity,transfer):
    """Finite support linear edge approximation, no per-tap image given to decoders."""
    count = len(sensed)
    output = np.zeros((3,count,9,2,H,W),np.uint8)
    dose = weights(polarity)
    for j,h in enumerate(hom):
        inv = np.linalg.inv(h)
        u,v = np.meshgrid(np.arange(W),np.arange(H))
        x,y,area = inverse_points(u,v,inv)
        span = np.sqrt(area)*(1.65 if transfer else 1.22)
        for i in range(9):
            # Only calculate coverage on the union of possible illuminated pixels.
            # A fixed noise field below is shared, even where the support changes.
            pos = sensed[:,i]
            lo = pos.min((0,1,2))-D/2-span.max()
            hi = pos.max((0,1,2))+D/2+span.max()
            crop = (x>=lo[0])&(x<=hi[0])&(y>=lo[1])&(y<=hi[1])
            ii,jj = np.nonzero(crop)
            dx = x[ii,jj]-pos[...,0,None]
            dy = y[ii,jj]-pos[...,1,None]
            r = np.sqrt(dx*dx+dy*dy).min(axis=2)
            coverage = np.clip(.5+(D/2-r)/span[ii,jj],0.,1.)
            if transfer:
                coverage = coverage**2*(3-2*coverage)
            # Rounding before temporal pooling prevents floating noise from marking
            # which side of an exact analytic time reversal the sample came from.
            c = np.rint(coverage*65535).astype('i8')
            k = np.rint(dose[:,i,j]*360).astype('i8')
            signal = k@c.transpose(1,0,2).reshape(9,-1)
            signal = signal.reshape(3,count,-1)/(360.*65535.)
            rng = np.random.default_rng([451406,seed,i,j])
            gain = rng.uniform(120,218) if transfer else rng.uniform(145,202)
            stripe = np.cos(.42*jj+.21*ii+rng.uniform(0,2*np.pi))
            gain = gain*(1+(.25 if transfer else .12)*stripe**5)
            noise = rng.normal(0,7.5 if transfer else 4.,(H,W))[ii,jj]
            values = np.where(signal>0,np.rint(signal*gain+noise),0)
            output[:,:,i,j][:,:,ii,jj] = values.clip(0,255).astype('u1')
    if count==2:
        np.testing.assert_array_equal(output[0,0],output[0,1])
    return output


def carrier(seed,law,slot,hom):
    fields,sensed = sample_motion(seed,law,slot)
    h,_ = setup(seed,2,True,hom)
    frames = integrate(seed,h,sensed,fields['polarity'],law=='Q')
    return dict(seed=seed,slot=slot,hom=h,**fields,**pack(frames))


def build(part,law,j):
    out = file(part,law,j)
    prefix = part+'_'+law+'_'
    s = slice(j*N,(j+1)*N)
    with np.load(ROOT/'design.npz') as design:
        seeds,slot,keep = [design[prefix+k][s] for k in ('seed','slot','keep')]
        hom = design['hom']
    if out.exists():
        with np.load(out) as f:
            for k,v in [('seed',seeds),('slot',slot),('keep',keep)]:
                np.testing.assert_array_equal(f[k],v)
            if f['pixels'].size!=f['index'].size or f['counts'].sum()!=f['pixels'].size:
                raise ValueError('Partial bank')
        return 'verified'
    rows = [carrier(int(seed),law,int(c),hom) for seed,c in zip(seeds,slot)]
    arrays = {k:(np.concatenate if k in ('pixels','index') else np.stack)([r[k] for r in rows])
              for k in rows[0]}
    npz(out,keep=keep,**arrays)
    return 'built'


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('part',choices=SPLITS,nargs='+')
    args = arg.parse_args()
    (ROOT/'bank').mkdir(exist_ok=True,parents=True)
    for part in args.part:
        for law in SPLITS[part]:
            for j in shards(part,law):
                print(part,law,j,build(part,law,j),flush=True)
