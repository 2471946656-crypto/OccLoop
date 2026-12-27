"""Paired reflection supervision with a gated running surface map and local alignment."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b20_net import ROOT,load,SEEDS,norm,assignment


def reference(tag):
    with np.load(ROOT/f'{tag}.npz') as data:
        return torch.from_numpy(data['reference']).float().mean(-1)/255


def align(z,r=2):
    # Search translations in both directions, not just a central dot product.
    def one(a,b):
        n,k,c,h,w = a.shape
        width = w-2*r
        mid = a[...,r:w-r,r:w-r]
        mid = F.normalize(norm(mid).flatten(2),dim=-1)
        candidates = b.unfold(-2,width,1).unfold(-2,width,1)
        candidates = candidates.permute(0,1,3,4,2,5,6).reshape(n,k,-1,c,width,width)
        vec = F.normalize(norm(candidates).flatten(-3),dim=-1)
        return (mid@vec.flatten(1,2).transpose(1,2)).reshape(n,k,k,-1).amax(-1)
    return assignment((one(z[:,1],z[:,0])+one(z[:,0],z[:,1]).transpose(1,2))*.5)


class Reflect(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv2d(3,10,3,padding=1,padding_mode='replicate'),
                                    nn.SiLU(),nn.Conv2d(10,6,3,padding=1,padding_mode='replicate'))
        self.write = nn.Sequential(nn.Conv2d(4,6,1),nn.SiLU(),nn.Conv2d(6,1,1))

    def forward(self,x,flat=False):
        n = len(x)
        raw = x.reshape(-1,1,12,12)
        low = F.avg_pool2d(raw,3,1,1,count_include_pad=False)
        fields = self.encode(torch.cat([raw,norm(raw),norm(raw-low)],1))
        glare = fields[:,:1].sigmoid()*raw
        inferred = raw-glare
        state = 0.
        mass = 0.
        z = torch.cat([raw,glare,fields[:,1:2],norm(inferred),fields[:,2:]],1)
        for part in z.reshape(n*6,-1,8,12,12).unbind(1):
            feat = part[:,3:]
            if flat:
                w = torch.ones_like(part[:,:1])
            else:
                discrepancy = (feat-state).abs().mean(1,keepdim=True)
                w = self.write(torch.cat([part[:,:3],discrepancy],1)).sigmoid()
            mass = mass+w
            state = state+w/(mass+1e-5)*(feat-state)
        return align(state.reshape(n,2,3,5,12,12)),inferred.reshape_as(x)


def fit(seed,aux=True):
    torch.manual_seed(seed)
    x,y,_ = load(217000)
    ref = reference(217000)
    model = Reflect()
    opt = torch.optim.AdamW(model.parameters(),lr=.008)
    history = []
    for epoch in range(10):
        log = []
        for idx in torch.randperm(len(x)).split(40):
            score,rec = model(x[idx])
            ce = F.cross_entropy(12*score,y[idx])
            recon = (rec-ref[idx]).abs().mean()
            loss = ce+(3*recon if aux else 0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            log.append([ce.item(),recon.item()])
        history.append(np.mean(log,0))
    key = 'paired' if aux else 'noaux'
    np.savez(ROOT/f'{key}{seed}.npz',history=history,**{k:v.numpy() for k,v in model.state_dict().items()})
    print(key,seed,history[-1],flush=True)


def trained(seed,key='paired'):
    model = Reflect()
    with np.load(ROOT/f'{key}{seed}.npz') as f:
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
    return model.eval()


if __name__=='__main__':
    for i in SEEDS:
        fit(i)
        fit(i,False)
