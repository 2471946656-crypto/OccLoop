"""Fixed geometry, labels of paired conditions, carrier IDs and release masks."""
from pathlib import Path
import numpy as np

ROOT = Path('b45/lenses')
V, ERROR = .16, .020
LAWS = ('R','B')
BLOCKS = 12
TIMES = np.array([-1,-.75,-.5,-.25,0,.75,1.,1.25,2.])
OBS = TIMES[4:]
CASES = ['clean','angle1','angle2','angle3','stale1','stale2','stale3']
SELECT = np.tile(np.arange(4,9), (len(CASES),1))
for j in (1,2,3):
    SELECT[j,j], SELECT[j+3,j] = 8+j, 3+j


def design():
    with np.load('b45/design.npz') as original:
        d = dict(hom=original['hom'],times=TIMES,select=SELECT,cases=CASES,limits=[V,ERROR])
    for k,law in enumerate(LAWS):
        d[law+'_seed'] = np.stack([81200000+k*100000+j*100+
            np.random.default_rng([451201,k,j]).permutation(20) for j in range(BLOCKS)])
        d[law+'_keep'] = np.stack([np.random.default_rng([451202,k,j]).permutation(20)<18
                                    for j in range(BLOCKS)])
    return d


def file(law,j):
    return ROOT/'bank'/f'{law}{j:02d}.npz'


if __name__=='__main__':
    np.savez_compressed(ROOT/'design.npz', **design())
