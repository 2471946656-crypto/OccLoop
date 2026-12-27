"""Joint dense detection and identity learning from full synchronized RGB."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path('b17')
torch.set_num_threads(4)


def load(start):
    with np.load(ROOT/f'{start}.npz') as f:
        frames = f['frames'][:,[0,1,4,5]]
        pts = f['centers']
    return frames.reshape(-1,2,2,72,96,3),pts


def tensor(x):
    return torch.from_numpy(x).permute(0,1,2,5,3,4).reshape(-1,6,72,96).float()/255


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a,b,k,s in [(6,16,5,3),(16,24,3,1),(24,24,3,1),(24,24,3,1)]:
            layers.extend([nn.Conv2d(a,b,k,s,1,bias=False),nn.BatchNorm2d(b),nn.SiLU()])
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv2d(24,17,1)
        self.bias = nn.Parameter(torch.tensor(3.))
        self.scale = nn.Parameter(torch.tensor(2.))

    def forward(self,x):
        y = self.out(self.body(x))
        return y[:,0],F.normalize(y[:,1:],dim=1)

    def affinity(self,a,b):
        return self.bias-self.scale.exp()*(a[:,:,None]-b[:,None]).square().sum(-1)


def objective(net,x,pts):
    heat,desc = net(x)
    p = pts.flatten(0,1)
    visible = p[:,:,0]>=0
    row,col = torch.meshgrid(torch.arange(24),torch.arange(32),indexing='ij')
    d2 = ((p[:,:,None,None,0]-1-3*col)**2+(p[:,:,None,None,1]-1-3*row)**2)/9
    target = (torch.exp(-d2/.85)*visible[:,:,None,None]).amax(1)
    detect = F.binary_cross_entropy_with_logits(heat,target,weight=1+18*target)
    # Soft local readout at supervised peaks for training only.
    attention = (heat[:,None]-2*d2).flatten(2).softmax(2)
    emb = F.normalize(attention@desc.flatten(2).transpose(1,2),dim=-1)
    logits = net.affinity(emb[::2],emb[1::2])
    mask = visible[::2,:,None]&visible[1::2,None,:]
    truth = torch.eye(5).expand_as(logits)
    ident = F.binary_cross_entropy_with_logits(logits[mask],truth[mask])
    return detect*6+ident


def fit():
    torch.manual_seed(17)
    x,p = load(170000)
    p = torch.from_numpy(p)
    net = Memory()
    opt = torch.optim.AdamW(net.parameters(),lr=.004)
    for epoch in range(14):
        if epoch==11:
            opt.param_groups[0]['lr'] = .001
        for idx in torch.randperm(len(x)).split(32):
            batch = tensor(x[idx.numpy()])
            opt.zero_grad()
            loss = objective(net,batch,p[idx])
            loss.backward()
            opt.step()
        print(epoch,round(float(loss.detach()),4),flush=True)
    np.savez(ROOT/'weights.npz',**{k:v.numpy() for k,v in net.state_dict().items()})
    print(sum(v.numel() for v in net.parameters()))


def restore():
    net = Memory()
    with np.load(ROOT/'weights.npz') as f:
        net.load_state_dict({k:torch.from_numpy(v) for k,v in f.items()})
    return net.eval()


if __name__=='__main__':
    fit()
