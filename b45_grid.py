"""B45 public constants. Seconds, world coordinates, zero-based arrays."""
from pathlib import Path
from itertools import combinations, permutations
import numpy as np

ROOT = Path('b45')
T = 1.4
STEP = T/16
TICKS = np.arange(2,15)
GRID = TICKS*STEP
PAIRS = np.array(list(combinations(range(len(GRID)),2)))
P = np.array(list(permutations(range(3))))
OUT = np.r_[np.arange(-5,0)*.04,T+np.arange(1,6)*.04]
TIMES = np.r_[OUT,GRID,GRID]
REPS = 2
SIZE = 20
SPLITS = {'train':16,'cal':5,'A':12,'B':12,'C':12,'D':12}
THRESH = .0625*9/16


def indices(domain):
    return range(SPLITS[domain])


def file(domain,j):
    return ROOT/'bank'/f'{domain}{j:02}.npz'


def choice(x):
    """Closest pair in squared center-time distance, lexicographically first on ties."""
    return np.square(np.asarray(x)[...,None,:]-GRID[PAIRS]).sum(-1).argmin(-1)


def design():
    with np.load('b44/axis/design.npz') as src:
        base = src['hom']
    # Same V003 pinhole planes. Enlarge field of view slightly about the image center.
    lock = dict(hom=np.array([[.92,0,.08*79.5],[0,.92,.08*59.5],[0,0,1]])@base,
                outer=OUT,grid=GRID,pairs=TICKS[PAIRS])
    for i,d in enumerate(SPLITS):
        # C and D share every random variable except the gate trigger.
        k = min(i,4)
        lock[d+'_seed'] = np.stack([70000000+100000*k+100*j+
                                    np.random.default_rng([4501,k,j]).permutation(SIZE)
                                    for j in indices(d)])
        lock[d+'_keep'] = np.stack([np.random.default_rng([4502,k,j]).permutation(SIZE)<18
                                    for j in indices(d)])
    for stride in (36,60,108):
        n = sum(length//stride for length in (7188,900,1800,910))
        lock[f'release_{stride}'] = np.random.default_rng([4503,stride]).permutation(n)<9*n//10
    return lock


if __name__=='__main__':
    np.savez_compressed(ROOT/'design.npz',**design())
