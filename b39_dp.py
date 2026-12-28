"""Relative-permutation acceleration DP, equivalent to b33_dp.smooth."""
from itertools import combinations
from b39_bank import ROOT,TEST,Path
from b33_dp import np,GRID,PERM,INV
from b33 import release
import json

REL = np.array([[np.where((PERM==p[m.argsort()]).all(1))[0][0] for p in PERM] for m in PERM])
TRAIN = range(36,58)
CAL = range(58,64)


def load(runs,rep=0):
    rows = []
    for j in runs:
        root = ROOT if j>=64 else Path('b38')
        with np.load(root/f'run{j}.npz') as f:
            z = f['observed'][...,:2].mean(2).astype(float)
            x = f['centers']
            rng = np.random.default_rng(39000000+j+rep*1000)
            noise = rng.normal(size=x.shape)*rng.uniform(.012,.036,(len(x),1,1,1))
            drift = rng.uniform(-.055,.055,(len(x),1,1,2))*GRID[None,:,None,None]
            rows.append((z,x+noise+drift,f['label'],f['seed']))
    return tuple(map(np.concatenate,zip(*rows)))


def dp(z,x,plan):
    # Same uniform time grid for the batch. Each cost measured in middle-frame order.
    a,b,c,d = (z[:,k] for k in (3,4,5,6))
    seq = [a,b,*[x[:,k] for k in plan],c,d]
    dt = np.diff([-.3,-.2,*GRID[list(plan)],1.2,1.3])
    state = np.full((len(z),6,6),np.inf)
    state[:,0,0] = 0
    for j in range(1,len(seq)-1):
        left = (seq[j][:,None]-seq[j-1][:,PERM])/dt[j-1]
        right = (seq[j+1][:,PERM]-seq[j][:,None])/dt[j]
        cost = ((left[:,:,None]-right[:,None])**2).sum((3,4))*2/(dt[j-1]+dt[j])
        new = np.empty_like(state)
        for m,rel in enumerate(REL):
            if j==1 and m!=0:
                new[:,m] = np.inf
            else:
                new[:,m] = (state[:, :,m,None]+cost[:,rel[:,None],rel]).min(1)
        state = new
    return state.diagonal(axis1=1,axis2=2)[:,INV]


def margins(cost):
    a,b = np.sort(cost,axis=-1)[...,:2].swapaxes(-1,0)
    return b-a,(b-a)/np.maximum(b,1e-10)


def calibrate():
    z,x,y,_ = load(CAL)
    selected = {}
    for budget in (2,3):
        entries = []
        for plan in combinations(range(9),budget):
            cost = dp(z,x,plan)
            err = cost.argmin(1)!=y
            for normalized,conf in enumerate(margins(cost)):
                keep = np.concatenate([release(r) for r in conf.reshape(-1,160)])
                entries.append(dict(plan=plan,normalized=normalized,wrong=int((keep&err).sum()),
                                    forced=int(err.sum())))
        entries.sort(key=lambda row:(row['wrong'],row['forced']))
        (ROOT/f'grid{budget}.json').write_text(json.dumps(entries,indent=2)+'\n')
        selected[budget] = entries[0]
        print(budget,entries[:4],flush=True)
    (ROOT/'fixed.json').write_text(json.dumps(selected,indent=2)+'\n')


if __name__=='__main__':
    calibrate()
