from pathlib import Path
import numpy as np

from b459_grid import D,V,EPS,P,GRID,BLOCKS,file as oldfile,ROOT as previous
from b4510_clock import plan

ROOT = Path('b45/clock')
LAWS = ('U','F')
BINS = dict(naive=(0.,0.),broad=(0.,.45),range=(.30,.45),low=(.30,.38),high=(.32,.45))
TIMING = {name:plan(GRID,3,V,D,EPS,1,0,lag)['indices'] for name,lag in BINS.items()}
TICKS = np.unique(np.concatenate(list(TIMING.values())))
SCENES = ('naive','broad','range','minus','central','plus')


def design():
    with np.load(previous/'design.npz') as f:
        data = dict(U_seed=f['U_seed'],U_keep=f['U_keep'],hom=f['hom'],ticks=TICKS,
                    limits=[D,V,EPS],clock=list(BINS.values()),names=list(BINS),**TIMING)
    data['F_seed'] = np.stack([80000000+j*100+np.random.default_rng([451001,j]).permutation(20)
                               for j in range(BLOCKS)])
    data['F_keep'] = np.stack([np.random.default_rng([451002,j]).permutation(20)<18
                               for j in range(BLOCKS)])
    return data


def file(law,j):
    return ROOT/'bank'/f'{law}{j:02d}.npz'


if __name__=='__main__':
    np.savez_compressed(ROOT/'design.npz',**design())
