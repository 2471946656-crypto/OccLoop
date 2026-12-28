"""Training supervision from feasible continuations, never an inference input."""
from b39_dp import ROOT,np,json,TRAIN,load,dp,combinations,PERM,GRID
import torch
from torch import nn
from torch.nn import functional as F


def actions(k):
    best = json.loads((ROOT/'fixed.json').read_text())[str(k)]
    plan = tuple(best['plan'])
    options = [(plan[0],*rest) for rest in combinations(range(plan[0]+1,9),k-1)]
    return options,options.index(plan),best['normalized']


def features(entry,pilot,tick):
    # Five pre-occlusion frames only. Pilot positions unordered.
    n = len(entry)
    recent = entry[:,-1]
    v = (recent-entry[:,0])/.4
    base = np.column_stack([entry.reshape(n,-1),v.reshape(n,-1),np.abs(v[...,0]).max(1)])
    guess = recent+v*(GRID[tick]+.2)
    sorted_xy = np.take_along_axis(pilot,pilot[...,0].argsort(1)[...,None],axis=1)
    distances = np.linalg.norm(sorted_xy-np.roll(sorted_xy,1,axis=1),axis=2)
    loss = ((guess[:,None]-sorted_xy[:,PERM])**2).sum((2,3))
    best = sorted_xy[np.arange(n)[:,None],PERM[loss.argmin(1)]]
    direction = (best-recent)/(GRID[tick]+.2)
    extra = [sorted_xy.reshape(n,-1),distances,np.sort(loss),np.diff(np.sort(loss)[:,:2],axis=1),
             direction.reshape(n,-1),(direction-v).reshape(n,-1),np.std(pilot[...,1],axis=1)]
    for tick2 in range(tick+1,9):
        future = best+direction*(GRID[tick2]-GRID[tick])
        extra.append(np.linalg.norm(future-np.roll(future,1,axis=1),axis=2).min(1))
    return base,np.column_stack([base,*extra])


class Value(nn.Module):
    def __init__(self,d,m):
        super().__init__()
        self.register_buffer('mean',torch.zeros(d))
        self.register_buffer('scale',torch.ones(d))
        self.net = nn.Sequential(nn.Linear(d,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,m))

    def forward(self,x):
        return self.net((x-self.mean)/self.scale)


def train(x,target,seed=39):
    torch.manual_seed(seed)
    model = Value(x.shape[1],target.shape[1])
    x,y = torch.Tensor(x),torch.Tensor(target)
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(.001))
    opt = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.02)
    for epoch in range(28):
        for j in torch.randperm(len(y)).split(256):
            loss = F.binary_cross_entropy_with_logits(model(x[j]),y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def fit():
    torch.set_num_threads(2)
    z,x,y,seeds = load(TRAIN)
    for k in (2,3):
        plans,ref,norm = actions(k)
        tick = plans[0][0]
        target = np.column_stack([dp(z,x,p).argmin(1)!=y for p in plans])
        inputs = features(z[:,:5],x[:,tick],tick)
        nets = [train(f,target) for f in inputs]
        torch.save([m.state_dict() for m in nets],ROOT/f'value{k}.pt')
        np.savez_compressed(ROOT/f'train{k}.npz',seeds=seeds,plans=plans,errors=target,
                            prior=target.mean(0),entry=inputs[0],features=inputs[1])
        print(k,plans,target.mean(0),flush=True)


if __name__=='__main__':
    fit()
