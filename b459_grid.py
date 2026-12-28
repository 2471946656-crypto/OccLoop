from pathlib import Path
import numpy as np

from b456_clearance import schedule
from b457_grid import V,D,EPS,P,BLOCKS

ROOT = Path('b45/horizon')
LAWS = ('C','E','U')
GRID = np.arange(21)/10
MODE = {'new':'bounded','spread':None,'old':'sharp'}
POLICY = {name:np.array(schedule(GRID,3,V,D,EPS,1,0,rule)['indices'] if rule else [0,5,10,15,20])
          for name,rule in MODE.items()}
TICKS = np.unique(np.concatenate(list(POLICY.values())))
TIMES = GRID[TICKS]


def design():
    with np.load('b45/design.npz') as source:
        d = dict(hom=source['hom'],ticks=TICKS,perms=P,limits=[D,V,EPS],**POLICY)
    for name in LAWS:
        k = int(name=='E')
        d[name+'_seed'] = np.stack([79000000+k*100000+j*100+
                           np.random.default_rng([45901,k,j]).permutation(20) for j in range(BLOCKS)])
        d[name+'_keep'] = np.stack([np.random.default_rng([45902,k,j]).permutation(20)<18
                                    for j in range(BLOCKS)])
    return d


def file(law,j):
    return ROOT/'bank'/f'{law}{j:02d}.npz'


if __name__=='__main__':
    np.savez_compressed(ROOT/'design.npz',**design())
