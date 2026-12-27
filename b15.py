"""Learn a two-view memory from sampled RGB via assignment cross entropy."""
from pathlib import Path
import csv
import json
import numpy as np
from b07 import P,soft

ROOT = Path('b15')
ROT = np.stack([np.rot90(np.arange(36).reshape(6,6),k).ravel() for k in range(4)])
MASK = np.eye(3)[P].astype('f')


def load(start):
    grid = np.load(ROOT/'grid.npy')
    if start>=155000:
        with np.load(ROOT/f'batch{start}.npz') as f:
            patch = f['patches'].reshape(-1,2,2,3,36,36,3)
            y = (f['truth'][:,None]==P).all(2).argmax(1)
        offset = grid-np.rint(grid.mean((3,4),keepdims=True)).astype(int)+18
        assert offset.min()>=0 and offset.max()<36
        data = np.stack([patch[:,t,v,j,idx[...,1],idx[...,0]]
            for (t,v,j) in np.ndindex(2,2,3)
            for idx in [offset[t,v,j].reshape(36,2)]],axis=1)
        return (data.reshape(-1,2,2,3,36,3).transpose(0,1,3,4,2,5).astype('f')-128)/64,y
    with np.load(ROOT/f'{start}.npz') as f:
        frames = f['frames']
        y = (f['truth'][:,None]==P).all(2).argmax(1)
    # B x time x lanes x spatial samples x cameras x RGB
    data = []
    for t in range(2):
        views = []
        for v in range(2):
            u,row = grid[t,v].reshape(3,36,2).transpose(2,0,1)
            views.append(frames[:,4*t+v,row,u])
        data.append(np.stack(views,-2))
    return (np.stack(data,1).astype('f')-128)/64,y


def unit(x):
    x = x-x.mean(-1,keepdims=True)
    norm = np.sqrt((x*x).sum(-1,keepdims=True)+1e-4)
    return x/norm,norm


def encode(w,x,select):
    a,b = w
    inputs = np.concatenate([x,np.ones_like(x[...,:1])],-1)
    h = np.tanh(inputs@a)
    z = h@b
    weights = soft(z[...,1]*select)
    m = (weights*z[...,0]).sum(-1)
    descriptor,norm = unit(m)
    return descriptor,(inputs,h,z,weights,m,norm)


def scores(left,right):
    # Shape B x entry x exit x rotations
    sim = np.einsum('bid,bjrd->bijr',left,right[:,:,ROT])
    return np.einsum('bij,pij->bp',sim.max(-1),MASK),sim


def gradient(w,x,y,mode):
    select = np.asarray(mode,dtype='f')[None,:,None,None,None]
    d,(inputs,h,z,g,m,norm) = encode(w,x,select)
    logits,sim = scores(d[:,0],d[:,1])
    prob = soft(6*logits)
    loss = -np.log(prob[np.arange(len(y)),y]).mean()
    prob[np.arange(len(y)),y] -= 1
    ds = np.einsum('bp,pij->bij',prob*6/len(y),MASK)[...,None]
    ds = ds*np.eye(4,dtype='f')[sim.argmax(-1)]
    dd = np.zeros_like(d)
    dd[:,0] = np.einsum('bijr,bjrd->bid',ds,d[:,1][:,:,ROT])
    for k,rot in enumerate(ROT):
        dd[:,1][:,:,rot] += np.einsum('bij,bid->bjd',ds[...,k],d[:,0])
    dm = (dd-d*(d*dd).sum(-1,keepdims=True))/norm
    dm = (dm-dm.mean(-1,keepdims=True))[...,None]
    dz = np.stack([dm*g,dm*g*(z[...,0]-m[...,None])*select],-1)
    dh = (dz@w[1].T)*(1-h*h)
    return loss,[inputs.reshape(-1,4).T@dh.reshape(-1,8),h.reshape(-1,8).T@dz.reshape(-1,2)]


def train(x,y,mode):
    rng = np.random.default_rng(15)
    w = [rng.normal(0,.35,s).astype('f') for s in [(4,8),(8,2)]]
    m,v = [[np.zeros_like(a) for a in w] for _ in range(2)]
    for i in range(1,401):
        idx = rng.integers(len(y),size=32)
        _,grad = gradient(w,x[idx],y[idx],mode)
        for a,b,c,g in zip(w,m,v,grad):
            b[:] = .9*b+.1*g
            c[:] = .999*c+.001*g*g
            a -= .012*(b/(1-.9**i))/(np.sqrt(c/(1-.999**i))+1e-7)
    return w


def rule(x,threshold,sharp,channel):
    chroma = x[...,0]-x[...,2]
    weights = soft(np.minimum(chroma-threshold,0)*sharp)
    pixels = x.mean(-1) if channel==3 else x[...,channel]
    desc,_ = unit((weights*pixels).sum(-1))
    return scores(desc[:,0],desc[:,1])[0].argmax(1)


def prep():
    x,y = load(150000)
    for name,mode in [('learned',[1,1]),('uniform',[0,0]),('entry',[1,0]),('exit',[0,1])]:
        np.savez(ROOT/f'{name}.npz',*train(x,y,mode))
    x,y = load(152000)
    grid = [(t,s,c) for t in [.25,.6,1,1.4] for s in [0,2,6,12] for c in range(4)]
    best = min(grid,key=lambda cfg:int((rule(x,*cfg)!=y).sum()))
    (ROOT/'config.json').write_text(json.dumps(best)+'\n')
    print(best)


if __name__=='__main__':
    prep()
