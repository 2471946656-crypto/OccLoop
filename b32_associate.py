"""Forced single-choice baselines. Do not imply uniqueness."""
import numpy as np
from b32_reach import PERM,GRID,INV,STATIC,read,schedule
from b32_bank import DEV,ROOT


def track(obs,x,plan,velocity=False):
    # Centers remain in entry identity order. No observations between samples.
    z = obs[...,:2].mean(2)
    older,last = z[:,3],z[:,4]
    n = len(z)
    i = np.arange(n)
    t = np.full(n,-.2)
    step = np.full(n,.1)
    for j in range(plan.shape[1]+1):
        if j==plan.shape[1]:
            now = z[:,5]
            time = np.full(n,1.2)
        else:
            now = x[i,plan[:,j]]
            time = GRID[plan[:,j]]
        estimate = last
        if velocity:
            estimate = last+(last-older)*((time-t)/step)[:,None,None]
        cost = ((estimate[:,None]-now[:,PERM])**2).sum((2,3))
        k = cost.argmin(1)
        older,last = last,now[i[:,None],PERM[k]]
        step,t = time-t,time
    return INV[k]


if __name__=='__main__':
    obs,x = read(DEV)
    truth = np.load(ROOT/f'tracks{DEV}.npz')['label']
    for name in [*STATIC,'active']:
        print(name,[(track(obs,x,schedule(x,name),v)==truth).mean() for v in (False,True)])
