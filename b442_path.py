"""Local four-point tracks, marginal association, and shared vs independent motion modes."""
from math import log
import numpy as np
import torch
from torch import nn
from b422_fit import EXIT, FIRST, SECOND

# For each ingress index, enumerate all choices of two interior points and one exit point.
I,U,V,J = np.indices((3,3,3,3)).reshape(4,-1)
BUNDLE = np.arange(3)*27+FIRST*9+SECOND*3+EXIT
# Average and change of lateral progress after subtracting the boundary velocity term.
# The two last columns give the displacement-dependent noise slopes, in plane units.
MOTION = np.array([[.50,.36,.095,.085],[.50,.04,.115,.080],
                   [.92,.20,.195,.160],[.18,.25,.130,.115],
                   [.50,.27,.200,.300]],dtype='f')
K = len(MOTION)
TYPES = ('joint','shared','separate','single','plain')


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


def combine(score,kind='joint',hard=False,paths=None):
    """[B,81,K] -> [B,6]. Marginalize two matchings and K + K^3 motion explanations."""
    k = score.shape[-1]
    if paths is None:
        paths = torch.as_tensor(BUNDLE,dtype=torch.long,device=score.device)
    shared = torch.logsumexp(score[:,paths].sum(2),-1)-log(k)
    if kind in ('single','shared'):
        joint = shared
    else:
        separate = (torch.logsumexp(score,-1)-log(k))[:,paths].sum(-1)
        if kind=='separate':
            joint = separate
        else:
            joint = torch.logaddexp(shared,separate)-log(2.)
    out = joint.reshape(-1,6,36)
    return out.amax(2) if hard else torch.logsumexp(out,2)


def encode(c,kind='joint'):
    feat,raw = local(c)
    p = prior(raw,single=kind=='single')
    if kind=='plain':
        p = np.zeros_like(p)
    return torch.from_numpy(feat),torch.from_numpy(p)


class Paths(nn.Module):
    def __init__(self,kind='joint'):
        super().__init__()
        assert kind in TYPES
        self.kind = kind
        self.register_buffer('paths',torch.tensor(BUNDLE,dtype=torch.long),persistent=False)
        self.body = nn.Sequential(nn.Linear(19,32),nn.SiLU(),nn.Linear(32,20),nn.SiLU(),
                                  nn.Linear(20,1 if kind=='single' else K))

    def forward(self,x,p,interpretation=None,hard=False):
        z = p+self.body(x)
        return combine(z,interpretation or self.kind,hard,self.paths)


@torch.no_grad()
def infer(net,c,interpretation=None,hard=False):
    out = []
    for i in range(0,len(c),384):
        x,p = encode(c[i:i+384],net.kind)
        out.append(net(x,p,interpretation,hard))
    return torch.cat(out).numpy()
