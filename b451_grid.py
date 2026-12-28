"""B45.1 experiment grid for the independently moving targets."""
import numpy as np
from b45_grid import ROOT, P, TIMES, STEP

BASE = ROOT/'certainty'
TICKS = np.array([4,5,6,10,11,12])
PAIRS = np.array([[1,4],[0,3],[2,5],[0,5],[2,4]])
OBS = np.r_[np.arange(10),10+TICKS-2,23+TICKS-2]
STAMPS = TIMES[OBS]
V,A = .65,1.69
EPS = .030
FOLDS = dict(train=16,cal=10,T=20,J=20,H=20,S=20,guard=10)


def design():
    with np.load(ROOT/'design.npz') as f:
        lock = dict(hom=f['hom'],ticks=TICKS,pairs=TICKS[PAIRS],times=STAMPS,permutations=P)
    for name,n in FOLDS.items():
        domain = dict(train=0,cal=1,T=2,J=2,H=2,S=3,guard=4)[name]
        lock[name+'_seed'] = np.stack([71000000+domain*100000+100*i+
                                      np.random.default_rng([45101,domain,i]).permutation(20) for i in range(n)])
        lock[name+'_keep'] = np.stack([np.random.default_rng([45102,domain,i]).permutation(20)<18
                                      for i in range(n)])
    return lock


def file(name,i):
    return BASE/'bank'/f'{name}{i:02}.npz'


if __name__=='__main__':
    np.savez_compressed(BASE/'design.npz',**design())
