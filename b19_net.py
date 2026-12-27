"""Causal pitch filtering and open-set memory over shared RGB proposals."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b18_model import labels,mlp
from b19_obs import ROOT,K,T,load

torch.set_num_threads(2)
SEEDS = (19,20,21)
GRID = torch.arange(16.,61.,2.)


def chroma(q):
    return q/q.sum(-1,keepdim=True).clamp_min(1)


def project(t,angle):
    f = 36/np.tan(np.deg2rad(18))
    a = torch.deg2rad(angle)
    y = (35.5-t[...,1])/f
    r = 1+y*a.sin()
    return torch.stack([47.5+(t[...,0]-47.5)/r,35.5-f*y*a.cos()/r],-1)


def pair(t,v,angle):
    uv = project(t,angle)
    pos = torch.linalg.vector_norm(uv.unsqueeze(-2)-v[...,None,:,:2],dim=-1)
    rgb = torch.linalg.vector_norm(chroma(t[...,None,2:5])-chroma(v[...,None,:,2:5]),dim=-1)
    cost = (pos+10*rgb).masked_fill(v[...,None,:,5]==0,1e3)
    return pos,rgb,cost


@torch.no_grad()
def votes(x):
    out = []
    for batch in x.split(128):
        t,v = batch[:,:,0],batch[:,:,1]
        _,_,cost = pair(t.unsqueeze(2),v.unsqueeze(2),GRID[None,None,:,None])
        best = cost.amin(-1)
        out.append((torch.exp(-.5*(best/1.6)**2)*(t[:,:,None,:,5]>0)).sum(-1))
    return torch.cat(out)


def evidence(x,angle):
    t,v = x[:,:,0],x[:,:,1]
    pos,rgb,cost = pair(t,v,angle.unsqueeze(-1))
    idx = cost.argmin(-1)
    def choose(q):
        return q.gather(-1,idx.unsqueeze(-1)).squeeze(-1)
    side = v[...,5].gather(-1,idx)
    return torch.stack([choose(pos).clamp_max(24)/3,choose(rgb)*10,
                        t[...,5]/60,side/60,t[...,6],t[...,7],t[...,8]],-1),cost.amin(-1)


class Loop(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(len(GRID),32,batch_first=True)
        self.angle = nn.Linear(32,1)
        self.accept = mlp(7)
        self.embed = nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,8))
        self.link = mlp(8)

    def estimate(self,h,reset=False):
        obs = (h-h.mean(-1,keepdim=True))*4
        state,_ = self.cell(obs.reshape(-1,1 if reset else 2*T,len(GRID)))
        return self.angle(state).reshape(-1,2)*10+38

    def memory(self,t,raw=False):
        rgb = t[...,2:5]
        code = rgb/255 if raw else chroma(rgb)
        area = t[...,5:6].clamp_min(1).log()/4
        return self.embed(torch.cat([code*3,area,t[...,6:10]],-1))

    def forward(self,x,h,reset=False,oracle=None,raw=False):
        angle = self.estimate(h,reset) if oracle is None else oracle
        e,_ = evidence(x,angle)
        gate = self.accept(e).squeeze(-1)
        a,b = self.memory(x[:,:,0],raw).unbind(1)
        sim = self.link((a[:,:,None]-b[:,None]).abs()*5).squeeze(-1)
        return angle,gate,sim


def fit(seed,raw=False):
    torch.manual_seed(seed)
    x,y,angles = load(200000)
    z = labels(x,y)
    x = torch.from_numpy(x)
    gt = torch.tensor(angles,dtype=torch.float32)[:,None]
    h = votes(x)
    net = Loop()
    opt = torch.optim.AdamW(net.parameters(),lr=.006)
    history = []
    for epoch in range(32):
        log = []
        for seq in torch.randperm(len(x)//T).split(25):
            ix = (seq[:,None]*T+torch.arange(T)).flatten()
            obs,ids = x[ix],z[ix]
            a,g,s = net(obs,h[ix],raw=raw)
            valid = obs[:,:,0,:,5]>0
            target = ids>=0
            match = target[:,0,:,None]&target[:,1,None,:]
            same = ids[:,0,:,None]==ids[:,1,None,:]
            cal = F.smooth_l1_loss((a-gt[ix])/4,torch.zeros_like(a))
            det = F.binary_cross_entropy_with_logits(g[valid],target[valid].float())
            link = F.binary_cross_entropy_with_logits(s[match],same[match].float())
            loss = .6*cal+det+link
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            log.append([cal.item(),det.item(),link.item()])
        history.append(np.mean(log,0))
    key = 'raw' if raw else 'loop'
    print(key,seed,history[-1],flush=True)
    np.savez(ROOT/f'{key}{seed}.npz',history=history,**{k:v.numpy() for k,v in net.state_dict().items()})


def restore(seed,raw=False):
    key = 'raw' if raw else 'loop'
    model = Loop()
    with np.load(ROOT/f'{key}{seed}.npz') as f:
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
    return model.eval()


if __name__=='__main__':
    for raw in (False,True):
        for i in SEEDS:
            fit(i,raw)
