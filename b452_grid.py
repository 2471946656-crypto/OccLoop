"""Public B45.2 grid. Independent carrier draws shared by all six interventions."""
import numpy as np
from b451_grid import BASE as PREV, OBS, STAMPS, P, V, A

ROOT = PREV.parent/'translation'
SCENES = ('clean','shift','ghost','both','stale','near')
LAWS = ('W','T')
IND = np.r_[np.arange(10),11,14,17,20]
IDS,TIMES = OBS[IND],STAMPS[IND]


def design():
    with np.load(PREV/'design.npz') as before:
        out = dict(hom=before['hom'],time=TIMES,perms=P,scenes=SCENES)
    for k,law in enumerate(LAWS):
        out[law+'_seed'] = np.stack([72000000+100000*k+j*100+
                                     np.random.default_rng([45201,k,j]).permutation(20)
                                     for j in range(20)])
        out[law+'_keep'] = np.stack([np.random.default_rng([45202,k,j]).permutation(20)<18
                                     for j in range(20)])
    return out


def file(law,j):
    return ROOT/'bank'/f'{law}{j:02}.npz'


if __name__=='__main__':
    np.savez_compressed(ROOT/'design.npz',**design())
