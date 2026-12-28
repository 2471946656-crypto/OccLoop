"""Permutation-invariant moments and paired proposal features. Pure NumPy."""
import numpy as np


def moments(c):
    """Only unordered snapshots, frame means and timing. No proposed or accepted identity."""
    c = np.nan_to_num(c).astype('d')
    avg = c.mean(axis=2)
    def edge(points,sign):
        x = points.mean(1)
        v = ((points-x[:,None])*np.arange(-2,3)[None,:,None]).sum(1)
        return x+.4*sign*v,v
    a,v = edge(avg[:,:5],1)
    b,w = edge(avg[:,5:10],-1)
    u = np.array([.375,.625])[None,:,None]
    mean = (a[:,None]+u*u*(3-2*u)*(b-a)[:,None]+
            u*(1-u)*((1-u)*v[:,None]-u*w[:,None]))
    r = avg[:,10:]-mean
    x,y = np.moveaxis(c[:,10:]-avg[:,10:,None,:],3,0)
    xx,xy,yy = [(q).mean(2) for q in [x*x,x*y,y*y]]
    # No correspondence between the two anonymous sets is computed here.
    values = np.column_stack([abs(r[:,:,0]),abs(r[:,1]-r[:,0]),abs(r.mean(1)),
                              xx,yy,abs(xy),abs(xx[:,1]-xx[:,0]),abs(yy[:,1]-yy[:,0]),
                              abs(xy[:,1]-xy[:,0]),xy[:,1]*xy[:,0]])
    return values.astype('f')


def trace(now,valid):
    """Return past first and second moments, plus a warm-up indicator."""
    n,t,d = now.shape
    state = np.zeros((n,2*d+1),dtype='f')
    out = np.empty((n,t,2*d+1),dtype='f')
    for i in range(t):
        out[:,i] = state
        state = advance(state,now[:,i],valid[:,i])
    return out


def advance(state,current,valid):
    val = np.column_stack([current,current*current,np.ones(len(current),dtype='f')])
    return np.where(valid[:,None],.875*state+.125*val,state)


def prepare(z,temperature):
    """One row per unique exit class even with multiple votes for the same identity."""
    value = z/np.array(temperature)
    rel = value-value.max(axis=-2,keepdims=True)
    p = np.exp(rel)
    p /= p.sum(-2,keepdims=True)
    first = z.argmax(-2)
    indicators = first[...,None,:]==np.arange(6)[:,None]
    available = indicators.any(-1)
    x = np.concatenate([np.arcsinh(rel),p,indicators.mean(-1,keepdims=True)],-1)
    return x.astype('f'),available,first[...,-1]


def rows(x,current,past,kind):
    if kind=='votes_only':
        return x
    ctx = current if kind=='current' else np.concatenate([current,past],-1)
    return np.concatenate([x,np.broadcast_to(ctx[...,None,:],(*x.shape[:-1],ctx.shape[-1]))],-1)


def compare_inputs(h,anchor,k):
    """The first k columns describe a proposed class. The remaining context is shared."""
    left = h[:,:,:k]
    right = np.broadcast_to(left[np.arange(len(h)),anchor,None],left.shape)
    tail = h[:,:,k:]
    return np.concatenate([left,right,tail],-1),np.concatenate([right,left,tail],-1)


def symmetric(p,q):
    """Two readings of the same contrast. First and last mean harm and rescue."""
    return .5*(p+q[...,::-1])


def decide(net_gain,available,anchor):
    offered = available & (np.arange(6)!=anchor[...,None])
    gain = np.where(offered,net_gain,-np.inf)
    return np.where(gain.max(-1)>0,gain.argmax(-1),anchor)
