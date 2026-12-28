"""Delayed six-hypothesis memory. No hidden coordinates or unrequested snapshots."""
import csv
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from b33_bank import ROOT, BANKS, PERM, GRID
from b32_reach import INV

PLANS = {3: np.array([[2,4,6],[1,3,5],[3,5,7]]),
         5: np.array([[0,2,4,6,8],[0,1,3,5,7],[1,3,5,7,8]])}


def load(base):
    parts = sorted(ROOT.glob(f'{base}_*.npz'))
    data = []
    for path in parts:
        with np.load(path) as f:
            data.append([f[k] for k in ('seed','observed','centers','label')])
    seed,obs,x,y = map(np.concatenate,zip(*data))
    assert np.array_equal(seed,np.arange(base,base+(1200 if base==410000 else 600)))
    return obs[...,:2].mean(2).astype(float),x,y


def acquire(x,k,action,sigma,drop,seed):
    rng = np.random.default_rng(seed)
    n = len(x)
    noise = rng.normal(size=x.shape)
    ticks = PLANS[k][action]
    lost = rng.integers(k,size=n) if drop else np.full(n,-1)
    ticks = ticks[np.arange(k)!=lost[:,None]].reshape(n,-1)
    i = np.arange(n)[:,None]
    return ticks,x[i,ticks]+noise[i,ticks]*sigma[:,None,None,None],lost


def velocity(z,ticks,points):
    n = len(z)
    i = np.arange(n)
    prev,last = z[:,3],z[:,4]
    t,dt = -.2,.1
    gap = np.full(n,np.inf)
    for j in range(points.shape[1]+1):
        now,time = (points[:,j],GRID[ticks[:,j],None,None]) if j<points.shape[1] else (z[:,5],1.2)
        pred = last+(last-prev)*(time-t)/dt
        costs = ((pred[:,None]-now[:,PERM])**2).sum((2,3))
        a,b = np.sort(costs,axis=1)[:,:2].T
        gap = np.minimum(gap,(b-a)/(b+1e-9))
        best = costs.argmin(1)
        prev,last = last,now[i[:,None],PERM[best]]
        dt,t = time-t,time
    return INV[best],gap


def ends(z):
    # Five outside frames per side. Extrapolate x to the tunnel boundaries.
    t = np.arange(2,7)/10
    coef = np.linalg.pinv(np.stack([t*0+1,t,t*t],1))
    a,u,_ = np.einsum('ij,njk->ink',coef,z[:,4::-1,:,0])
    b,v,_ = np.einsum('ij,njk->ink',coef,z[:,5:,:,0])
    return a,-u,b,v


def encode(z,ticks,points,sigma):
    n,m = ticks.shape
    a,u,b,v = ends(z)
    a,u = a[:,None,None],u[:,None,None]
    b,v = b[:,PERM[INV]][:,:,None],v[:,PERM[INV]][:,:,None]
    d = b-a
    t = GRID[ticks][:,None,:,None]
    pred = a+d*t*t*(3-2*t)+t*(1-t)*((1-t)*u-t*v)
    # Minimum squared horizontal matching for each hypothesis and timestamp.
    order = pred.argsort(-1).argsort(-1)
    xy = np.take_along_axis(points,points[...,0].argsort(-1)[...,None],axis=2)
    aligned = np.take_along_axis(xy[:,None],order[...,None],axis=3)
    r = aligned[...,0]-pred
    y = aligned[...,1]
    y = y-y.mean(-1,keepdims=True)
    penalty = ((u-.32*d)**2+(v-.58*d)**2).sum(-1)[:,:,0]
    cost = (r**2).sum(-1).mean(-1)+.04*penalty
    features = np.concatenate(np.broadcast_arrays(r*10,y*6,d*2,u*4,v*3,t*2-1,
                              sigma[:,None,None,None]*40),-1)
    return torch.Tensor(features),torch.Tensor(np.sqrt((r*r).mean(-1)+1e-6)),cost


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(21,24,batch_first=True)
        self.scale = nn.Linear(24,1)
        self.vote = nn.Linear(24,1)

    def forward(self,x):
        n,p,t,f = x.shape
        h,_ = self.gru(x.reshape(n*p,t,f))
        h = h.reshape(n,p,t,-1)
        s = .005+.12*self.scale(h).squeeze(-1).sigmoid()
        error = (x[...,:3]**2).mean(-1)*.01
        energy = .5*error/s.square()+s.log()
        score = self.vote(h).squeeze(-1)-energy
        return score.sum(-1),s


def context(z,k,sigma):
    a,u,_,_ = ends(z)
    return torch.Tensor(np.column_stack([a,4*u,k*np.ones(len(z))/5,sigma*40]))


def fit():
    z,x,y = load(BANKS[0])
    net = Memory()
    opt = torch.optim.Adam(net.parameters(),.004)
    rng = np.random.default_rng(33)
    # Withhold last 300 trajectories for the timing policy.
    for epoch in range(80):
        k = [3,5][epoch%2]
        sigma = rng.choice([0.,.012,.024],900)
        ticks,pts,_ = acquire(x[:900],k,rng.integers(3,size=900),sigma,epoch%5!=0,3300+epoch)
        inp,target,_ = encode(z[:900],ticks,pts,sigma)
        for j in rng.permutation(900).reshape(-1,100):
            score,s = net(inp[j])
            truth = torch.LongTensor(y[j])
            scale = s[torch.arange(len(j)),truth]
            residual = target[j][torch.arange(len(j)),truth]
            loss = F.cross_entropy(score,truth)+.15*(scale.log()+.5*(residual/scale)**2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
    net.eval()
    policy = nn.Sequential(nn.Linear(8,16),nn.Tanh(),nn.Linear(16,3))
    opt = torch.optim.Adam(policy.parameters(),.01)
    inputs,targets = [],[]
    with torch.no_grad():
        for j in range(48):
            k = [3,5][j%2]
            sigma = rng.choice([0.,.012,.024],300)
            inputs.append(context(z[900:],k,sigma))
            costs = []
            for a in range(3):
                ticks,pts,_ = acquire(x[900:],k,np.full(300,a),sigma,j%5!=0,8000+j)
                score,_ = net(encode(z[900:],ticks,pts,sigma)[0])
                costs.append(F.cross_entropy(score,torch.LongTensor(y[900:]),reduction='none').clamp(max=5))
            targets.append(torch.stack(costs,1))
    data,target = torch.cat(inputs),torch.cat(targets)
    for _ in range(160):
        loss = F.mse_loss(policy(data),target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save((net.state_dict(),policy.state_dict()),ROOT/'weights.pt')
    return net,policy.eval()


def release(conf):
    keep = np.zeros(len(conf),bool)
    keep[np.argsort(-conf,kind='stable')[:round(.9*len(conf))]] = True
    return keep


def compare(diff):
    counts = np.random.default_rng(33).choice(diff,(10000,len(diff))).sum(1)
    return [int(diff.sum()),*np.percentile(counts,[1.25,98.75]).tolist()]


@torch.no_grad()
def evaluate(base,net,policy):
    z,x,y = load(base)
    n = len(z)
    report = {}
    with (ROOT/f'{base}.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('seed k mode method action lost_slot tick_mask truth prediction confidence release rms_scale'.split())
        for k in PLANS:
            for mode in ('loss','noise','clean'):
                sigma = np.full(n,(.012 if base==420000 else .024) if mode!='clean' else 0.)
                selected = policy(context(z,k,sigma)).argmin(1).numpy()
                stats = {'actions':np.bincount(selected,minlength=3).tolist()}
                errors = {}
                for active in (False,True):
                    act = selected if active else np.zeros(n,int)
                    ticks,pts,lost = acquire(x,k,act,sigma,mode=='loss',base+k)
                    inp,target,cost = encode(z,ticks,pts,sigma)
                    score,s = net(inp)
                    methods = {'cubic':(-cost).argmax(1),'memory':score.argmax(1).numpy()}
                    conf = {'cubic':np.diff(np.sort(cost)[:,:2],axis=1).ravel(),
                            'memory':score.softmax(1).max(1).values.numpy()}
                    methods['velocity'],conf['velocity'] = velocity(z,ticks,pts)
                    for key,pred in methods.items():
                        name = key+('_active' if active else '')
                        c = conf[key]
                        keep = release(c)
                        wrong = (pred!=y)&keep
                        errors[name] = wrong.astype(int)
                        scale = s[np.arange(n),pred].mean(1).numpy() if key=='memory' else ['']*n
                        stats[name] = dict(forced=int((pred!=y).sum()),wrong=int(wrong.sum()),released=int(keep.sum()))
                        if key=='memory':
                            truth_s = s[np.arange(n),y]
                            truth_r = target[np.arange(n),y]
                            stats[name].update(sigma_rms=truth_s.square().mean().sqrt().item(),
                                               residual_rms=truth_r.square().mean().sqrt().item())
                        out.writerows(zip(np.arange(base,base+n),[k]*n,[mode]*n,[name]*n,act,lost,
                                          (2**ticks).sum(1),y,pred,c,keep.astype(int),scale))
                stats['saved'] = {key:compare(errors[key]-errors['memory_active'])
                                  for key in ['velocity','cubic','memory','cubic_active']}
                report[f'{k}_{mode}'] = stats
    (ROOT/f'{base}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(base,report['3_loss'],flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.manual_seed(33)
    model,selector = fit()
    for bank in BANKS[1:]:
        evaluate(bank,model,selector)
