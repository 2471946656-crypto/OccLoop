"""Numerical kernels copied from the frozen training pipeline by b444_export.py."""
from itertools import permutations
from pathlib import Path
import json
import numpy as np

CONFIG = json.loads(Path(__file__).with_name('config.json').read_text())
NAMES = CONFIG['components']
BANK = CONFIG['physics']
P = np.array(list(permutations(range(3))))
PERMS = {3:P}
I,U,V,J = np.indices((3,3,3,3)).reshape(4,-1)
EXIT = np.repeat(P.argsort(1),36,axis=0)
FIRST = np.tile(np.repeat(P,6,axis=0),(6,1))
SECOND = np.tile(P,(36,1))
BUNDLE = np.arange(3)*27+FIRST*9+SECOND*3+EXIT
MOTION = np.array([[0.5, 0.36000001430511475, 0.0949999988079071, 0.08500000089406967], [0.5, 0.03999999910593033, 0.11500000208616257, 0.07999999821186066], [0.9200000166893005, 0.20000000298023224, 0.19499999284744263, 0.1599999964237213], [0.18000000715255737, 0.25, 0.12999999523162842, 0.11500000208616257], [0.5, 0.27000001072883606, 0.20000000298023224, 0.30000001192092896]],dtype='f')


def smooth(c):
    z = c.copy()
    # Fit each exterior x-ordered track over the same five frames as the learned costs.
    t = np.arange(-2,3)*.1
    for idx in (slice(0,5),slice(5,10)):
        segment = c[:,idx]
        avg = segment.mean(1,keepdims=True)
        slope = ((segment-avg)*t[None,:,None,None]).sum(1,keepdims=True)/np.dot(t,t)
        z[:,idx] = avg+slope*t[None,:,None,None]
    return z


def local(c):
    """Geometry invariant to horizontal reflection and translations of both image planes."""
    assert c.ndim==4 and c.shape[1:]==(12,3,2)
    c = np.nan_to_num(c).astype('f')
    def boundary(z,sign):
        mean = z.mean(1)
        vel = ((z-mean[:,None])*np.arange(-2,3,dtype='f')[None,:,None,None]).sum(1)
        return mean+.4*sign*vel,vel
    a,v0 = boundary(c[:,:5],1)
    b,v1 = boundary(c[:,5:10],-1)
    x,y = a[:,I],b[:,J]
    v,w = v0[:,I,0],v1[:,J,0]
    dx = y[...,0]-x[...,0]
    dy = y[...,1]-x[...,1]
    def measure(t,z):
        correction = t*(1-t)*((1-t)*v-t*w)
        return z[...,0]-x[...,0]-correction,z[...,1]-x[...,1]-t*dy
    l,low = measure(.375,c[:,10,U])
    r,high = measure(.625,c[:,11,V])
    mid = .5*(l+r)
    step = r-l
    # No object indices, map location, timing labels, or simulator parameters enter the MLP.
    sign = dx/np.sqrt(.0025+dx**2)
    rel = mid-.5*dx
    feat = [abs(dx)/.35,sign*rel/.14,sign*step/.18,abs(rel)/.14,abs(step)/.18,
            sign*v/.18,sign*w/.18,abs(v)/.18,abs(w)/.18,abs(v-w)/.20,
            abs(low-high)/.06,abs(low+high)/.25,abs(low)/.14,abs(high)/.14,
            abs(step-.36*dx)/.12,abs(mid-.92*dx)/.15,abs(mid-.18*dx)/.15,
            abs(l)/.22,abs(r-dx)/.22]
    return (np.stack(feat,-1).clip(-7,7),np.stack([dx,mid,step,low-high],-1))


def prior(raw,scale=1.,lateral=1.,single=False):
    """Unnormalized log density for each admissible local track and kinematic template."""
    d,m,s,ry = [raw[...,i,None] for i in range(4)]
    table = MOTION[-1:] if single else MOTION
    mu,h,sd,sh = table.T
    a = scale*(.066+sd*abs(d))
    b = scale*(.040+sh*abs(d))
    rx = ((m-d*mu)/a)**2+((s-d*h)/b)**2
    # Smoothly limit the influence of outlying coordinates. Constant offsets cancel.
    return -(4*np.sqrt(1+.25*rx)-4)-np.log(a*b/.006)-.5*lateral*(ry/.055)**2


def tracks(c):
    """For every joint assignment, derive lateral and longitudinal residuals from measurements."""
    feat,raw = local(c)
    z = np.nan_to_num(c).astype('f')
    def edge(y,sgn):
        mean = y.mean(1)
        v = ((y-mean[:,None])*np.arange(-2,3,dtype='f')[None,:,None]).sum(1)
        return mean+.4*sgn*v
    start = edge(z[:,:5,:,1],1.)
    end = edge(z[:,5:10,:,1],-1.)
    lane = .5*(z[:,10,U,1]+z[:,11,V,1]-start[:,I]-end[:,J])
    d,m,g,r = np.moveaxis(raw[:,BUNDLE],-1,0)
    return (d,m,g,lane[:,BUNDLE],-r),raw


def dot(x,y):
    return (x*y).sum(-1)


def eliminate(residual,sigma,columns,lane):
    """Compute three quadratic forms and logdet for diagonal plus low-rank covariance."""
    inv = 1./(sigma*sigma)
    logdet = 2*np.log(sigma).sum(-1)
    factors = []
    def project(z):
        p = inv*z
        for a in factors:
            p = p-a*dot(a,z)[...,None]
        return p
    for u in columns:
        v = project(u)
        t = 1.+dot(v,u)
        factors.append(v/np.sqrt(t)[...,None])
        logdet += np.log(t)
    a = project(residual)
    b = project(lane)
    return logdet+dot(residual,a),dot(residual,b),dot(lane,b)


def nuisance(tr,config):
    """Integrate a shared motion phase, rate, carrier shift, longitudinal shear and twist."""
    d,m,g,q,r = tr
    b,e,shear,shift,twist = config
    mcols = [.365*d]
    gcols = [.245*d]
    if shift:
        mcols.append(np.full_like(d,shift))
        gcols.append(np.full_like(d,.45*shift))
    if twist:
        gcols.append(twist*q)
    mm,mq,qq = eliminate(m-.50*d,.060+b*abs(d),mcols,q)
    gg,gr,rr = eliminate(g-.27*d,.032+e*abs(d),gcols,r)
    # The *same* shear coefficient contributes to the two measurements.
    v = shear*shear
    amount = 1.+v*(qq+rr)
    energy = mm+gg+np.log(amount)-v*(mq+gr)**2/amount
    return -.5*(energy+dot(r,r)/(.041**2))


def logsum(x,axis,keep=False):
    a = x.max(axis,keepdims=True)
    out = a+np.log(np.exp(x-a).sum(axis,keepdims=True))
    return out if keep else np.squeeze(out,axis)


def logprob(z,axis=1):
    return z-logsum(z,axis,True)


def representation(logit,cfg):
    """One vector per scene, invariant to renaming the six exit classes."""
    cols = cfg['components']
    idx = [NAMES.index(k) for k in cols]
    n = sum(k in BANK for k in cols)
    z = logit[:,:,idx]
    lp = logprob(z/np.array(cfg['T'])[None,None])
    prob = np.exp(lp)
    # Density terms are comparable only for the generative group.
    likelihood = logsum(z[:,:,:n],1)
    evidence = logprob(likelihood)
    if cfg['variant']=='no_evidence':
        evidence = np.full_like(evidence,-np.log(n))
    prior = np.column_stack([np.log(.75)+evidence,np.full((len(z),len(cols)-n),np.log(.25/(len(cols)-n)))])
    order = np.sort(lp,axis=1)
    margin = order[:,-1]-order[:,-2]
    entropy = -(prob*lp).sum(1)
    agreement = np.matmul(prob.transpose(0,2,1),prob)
    i,j = np.triu_indices(len(cols),1)
    x = np.column_stack([np.log1p(margin).clip(0.,6.),entropy,prob.max(1),
                         evidence.clip(-12,0),agreement[:,i,j]])
    return x,prior,lp


def combine(log_w,lp):
    return logsum(logprob(log_w)[:,None,:]+lp,2)
