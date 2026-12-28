"""Single-packet stereo direction measurement. No alternate exposure as input."""
import numpy as np
from b4514_grid import W, MEAN_LAG

MOMENTS = ('linear','root','square','trim','clip','half','soft','strong')
QUALITY = ('width','spacing','brightness','light_imbalance','disagreement','size')
RIDGE = .003


def measure(counts,index,pixels,hom):
    """Read sparse *integrated* pixels. All operations are local to one exposure.

    Rows are independent nine-time packets. Camera order is fixed. No opposite
    trajectory, latent motion, class, pre-integration views or grouping flags.
    """
    if counts.ndim!=3 or counts.shape[1:]!=(9,2) or hom.shape!=(len(counts),2,3,3):
        raise ValueError('Expected N packets with two planar camera maps')
    b = counts.size
    row = np.repeat(np.arange(b),counts.ravel())
    if not len(row) or len(pixels)!=len(row) or len(index)!=len(row):
        raise ValueError('Missing or invalid frame buffer')
    camera = (row//18)*2+row%2
    h = np.linalg.inv(hom.reshape(-1,3,3))
    u,v = index%W,index//W
    def linear(i):
        return h[camera,i,0]*u+h[camera,i,1]*v+h[camera,i,2]
    z = linear(2)
    x,y = linear(0)/z,linear(1)/z
    area = abs(np.linalg.det(h))[camera]/abs(z)**3
    levels = pixels.astype(float)
    # Discard dark readout tails. The world-plane area corrects perspective.
    intensity = np.maximum(0.,levels-7.)
    w = intensity*area
    def total(value):
        return np.bincount(row,value,minlength=b)
    mass = total(w).clip(min=1.e-14)
    cx,cy = total(x*w)/mass,total(y*w)/mass
    a,c = x-cx[row],y-cy[row]
    # Split the unmarked pair along its largest principal axis.
    theta = .5*np.arctan2(total(2*w*a*c),total(w*(a*a-c*c)))
    side = a*np.cos(theta)[row]+c*np.sin(theta)[row]>0
    def centers(weight,slot):
        table = 2*row+slot
        def accum(q):
            return np.bincount(table,q,minlength=2*b)
        m = accum(weight)
        coords = np.stack([accum(x*weight),accum(y*weight)],-1)/m[:,None].clip(min=1.e-14)
        return coords.reshape(b,2,2),m.reshape(b,2)
    for _ in range(2):
        p,_ = centers(w,side)
        mid = p.mean(1)
        base = p[:,1]-p[:,0]
        side = ((x-mid[row,0])*base[row,0]+(y-mid[row,1])*base[row,1])>0
    pair,mass = centers(w,side)
    # Mark an unobserved or degenerate pair explicitly.
    ok = (mass.min(1)>1.e-6)&(np.linalg.norm(pair[:,0]-pair[:,1],axis=1)>.08)
    by_camera = pair.reshape(-1,2,2,2)
    axes = by_camera[:,:,1]-by_camera[:,:,0]
    flip = (axes[:,0]*axes[:,1]).sum(1)<0
    by_camera[flip,1] = by_camera[flip,1,::-1].copy()
    midpoint = by_camera.mean(1)
    swap = midpoint[:,0,0]>midpoint[:,1,0]
    midpoint[swap] = midpoint[swap,::-1].copy()
    midpoint[~ok.reshape(-1,2).all(1)] = np.nan
    # Estimate brightness from an intensity-weighted average; no oracle gain.
    mean = total(w*intensity)/total(w).clip(min=1.e-14)
    level = intensity/mean[row].clip(min=1.)
    variants = (level,np.sqrt(level),level**2,np.maximum(0.,level-.15),
                np.minimum(level,.8),(level>.55).astype(float),
                np.clip((level-.15)/.60,0.,1.),np.clip((level-.45)/.55,0.,1.))
    differences = []
    for alt in variants:
        p,_ = centers(alt*area,side)
        vector = (p[:,1]-p[:,0]).reshape(-1,2,2)
        l,r = vector[:,0],vector[:,1]
        # Principal difference of two unoriented axis angles modulo pi.
        d = np.arctan2(l[:,0]*r[:,1]-l[:,1]*r[:,0],(l*r).sum(1))
        differences.append((-d+np.pi/2)%np.pi-np.pi/2)
    diff = np.stack(differences,-1)
    mean = mean.reshape(-1,2)
    info = np.stack([np.linalg.norm(midpoint[:,0]-midpoint[:,1],axis=1),
                     mean.mean(1),abs(mean[:,0]-mean[:,1]),
                     np.std(diff,axis=1),counts.reshape(-1,2).mean(1)],axis=1)
    return dict(center=midpoint.reshape(-1,9,2,2),diff=diff.reshape(-1,9,len(MOMENTS)),
                info=info.reshape(-1,9,5))


def basis(obs):
    """Bounded odd components. A polarity change multiplies every column by -1."""
    width = obs['width']
    pre = (obs['diff']/(MEAN_LAG*width[:,:,None])).clip(-6.,6.)
    q = np.concatenate([width[:,:,None],obs['info']],axis=2)
    q = (q-[.032,.22,150.,25.,.02,110.])/[.012,.08,35.,30.,.015,35.]
    q = np.nan_to_num(q).clip(-3,3)
    odd = np.concatenate([pre,np.tanh(pre),np.tanh(.25*pre),
                          (q[:,:,:,None]*pre[:,:,None,:]).reshape(*width.shape,-1)],axis=2)
    return obs['polarity'][:,:,None]*odd


def fit_meter(obs,target):
    x = basis(obs).reshape(-1,len(MOMENTS)*(3+len(QUALITY)))
    y = target.reshape(-1)
    good = np.isfinite(x).all(1)&np.isfinite(y)
    x,y = x[good],y[good]
    rms = np.sqrt(np.mean(x*x,0)).clip(min=1.e-8)
    x /= rms
    v = np.linalg.solve(x.T@x+len(y)*RIDGE*np.eye(x.shape[1]),x.T@y)/rms
    return dict(coefficient=v.tolist(),ridge=RIDGE,training_shots=len(y),
                features=list(MOMENTS),modulation=list(QUALITY))


def readings(obs,meter):
    x = basis(obs)
    raw = x[:,:,:len(MOMENTS)].clip(-2.,2.)
    learned = (x@np.asarray(meter['coefficient'])).clip(-2.,2.)
    return np.concatenate([raw,learned[:,:,None]],axis=2)
