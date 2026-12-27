"""Four synchronized view/light observations, recurrent spatial memory."""
import itertools
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path('b20')
torch.set_num_threads(3)
SEEDS = (20,21,22)
PERM = np.array(list(itertools.permutations(range(3))))
IND = F.one_hot(torch.from_numpy(PERM),3).float().reshape(6,9)


def load(tag):
    with np.load(ROOT/f'{tag}.npz') as f:
        x = torch.from_numpy(f['patches']).float().mean(-1)/255
        y = torch.tensor((f['perm'][:,None]==PERM).all(-1).argmax(-1))
        clean = torch.from_numpy(f['clean'])
    return x,y,clean


def center(x):
    return x-x.mean((-1,-2),keepdim=True)


def norm(x):
    x = center(x)
    return x/(x.square().mean((-1,-2),keepdim=True)+1e-5).sqrt()


def assignment(sim):
    # perm[j] is the source identity of exit station j.
    return sim.reshape(-1,9)@IND.T


def match(code):
    z = F.normalize(center(code).flatten(-3),dim=-1)
    return assignment(z[:,1]@z[:,0].transpose(-2,-1))


class Surface(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.Sequential(nn.Conv2d(3,8,3,padding=1,padding_mode='replicate'),
                                  nn.SiLU(),nn.Conv2d(8,7,3,padding=1,padding_mode='replicate'))
        self.read = nn.Conv2d(5,1,1)

    def forward(self,x,flat=False):
        n = len(x)
        v = x.reshape(-1,1,12,12)
        local = F.avg_pool2d(v,3,1,1,count_include_pad=False)
        f = self.cell(torch.cat([v,norm(v),norm(v-local)],1))
        fields = f.reshape(n*6,-1,7,12,12)
        state = 0.
        mass = 0.
        for obs in fields.unbind(1):
            # Preserve a normalized running memory, downweight glare per pixel.
            w = torch.ones_like(obs[:,:1]) if flat else torch.sigmoid(obs[:,:1])
            mass = mass+w
            state = state+w/(mass+1e-5)*(obs[:,1:6]-state)
        detail = self.read(state).reshape(n,2,3,12,12)
        code = state.view(n,2,3,5,12,12)
        return match(code),detail,fields[:,:,6].reshape_as(x)


def fit(seed,aux=True):
    torch.manual_seed(seed)
    net = Surface()
    x,y,ref = load(210000)
    opt = torch.optim.AdamW(net.parameters(),lr=.008)
    log = []
    for epoch in range(9):
        stats = []
        for ix in torch.randperm(len(x)).split(45):
            obs = x[ix]
            logits,material,glare = net(obs)
            identity = F.cross_entropy(logits*10,y[ix])
            decomposition = F.smooth_l1_loss(material,ref[ix])
            # Clipping proxy is a diagnostic, not physical reflection truth.
            proxy = F.binary_cross_entropy_with_logits(glare,(obs>.96).float())
            loss = identity+(.9*decomposition+.15*proxy if aux else 0.)
            opt.zero_grad()
            loss.backward()
            opt.step()
            stats.append([identity.item(),decomposition.item(),proxy.item()])
        log.append(np.mean(stats,0))
    name = 'surface' if aux else 'id'
    np.savez(ROOT/f'{name}{seed}.npz',history=log,**{k:v.numpy() for k,v in net.state_dict().items()})
    print(name,seed,log[-1],flush=True)


def restore(seed,name='surface'):
    model = Surface()
    with np.load(ROOT/f'{name}{seed}.npz') as f:
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
    return model.eval()


if __name__=='__main__':
    for seed in SEEDS:
        fit(seed)
        fit(seed,False)
