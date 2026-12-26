"""Shared recurrent candidate scorer, trained by backpropagation through time."""
import numpy as np


def init(seed=42):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, .17, shape).astype("f") for shape in
            [(6,16), (16,16), (16,16), (16,), (16,1)]]


def forward(params, x, loops):
    w,u,c,b,o = params
    z = x @ w + b
    states = [np.zeros_like(z)]
    for _ in range(loops):
        h = states[-1]
        states.append(np.tanh(z + h@u + h.mean(1,keepdims=True)@c))
    logits = (states[-1]@o)[...,0]
    exp = np.exp(logits - logits.max(1,keepdims=True))
    return exp/exp.sum(1,keepdims=True), states


def loss_grad(params, x, y, loops):
    w,u,c,b,o = params
    p, states = forward(params,x,loops)
    idx = np.arange(len(y)), y
    loss = -np.log(p[idx]).mean()
    p[idx] -= 1
    dl = p[...,None]/len(y)
    outer = lambda a,b: np.einsum("bni,bnj->ij",a,b)
    grad = [np.zeros_like(a) for a in params]
    grad[4] = outer(states[-1],dl)
    dh = dl@o.T
    for k in range(loops,0,-1):
        dz = dh*(1-states[k]**2)
        old = states[k-1]
        grad[0] += outer(x,dz)
        grad[1] += outer(old,dz)
        grad[2] += old.mean(1).T @ dz.sum(1)
        grad[3] += dz.sum((0,1))
        dh = dz@u.T + dz.mean(1,keepdims=True)@c.T
    return loss, grad


def batch(rng,n=96):
    # Last token means absent. Inputs: distance, appearance, size, gap, null, reverse-motion mismatch.
    m = int(rng.integers(1,6))
    x = np.zeros((n,m+1,6),dtype="f")
    x[:,:m,0] = rng.uniform(0,5,(n,m))
    x[:,:m,1] = rng.integers(0,3,(n,m)).clip(0,1)
    x[:,:m,2] = rng.uniform(0,1.6,(n,m))
    x[:,:,3] = rng.integers(1,6,(n,1))/5
    x[:,-1,4] = 1
    y = rng.integers(0,m,n)
    y[rng.random(n)<.3] = m
    i = np.where(y<m)[0]
    x[i,y[i],0] = np.abs(rng.normal(0,.18+.22*x[i,0,3]))
    x[i,y[i],1] = 0
    x[i,y[i],2] = np.abs(rng.normal(0,.36,len(i)))
    # Synthetic hard negatives can match appearance and location but approach
    # from a different direction. Drop this cue on some training examples.
    x[:,:m,5] = rng.uniform(0, 3, (n,m))
    x[i,y[i],5] = np.abs(rng.normal(0,.26,len(i)))
    x[rng.random(n)<.2,:,5] = 0
    return x,y


def train():
    rng = np.random.default_rng(71)
    params = init()
    mom, var = [[np.zeros_like(p) for p in params] for _ in range(2)]
    for t in range(1,701):
        x,y = batch(rng)
        _,grads = loss_grad(params,x,y,1+(t%3))
        for p,g,m,v in zip(params,grads,mom,var):
            m[:] = .9*m + .1*g
            v[:] = .999*v + .001*g*g
            p -= .008*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
    return params
