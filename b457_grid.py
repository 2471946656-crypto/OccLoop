"""Frozen masks, shutter policies and public settings for B45.7."""
from pathlib import Path
from itertools import permutations
import numpy as np

from b456_clearance import schedule

ROOT = Path('b45/rotor')
TICKS = np.array([0,4,8,9,10,14,18])
STAMP = TICKS/10
TIMES = np.arange(19)/10
LAW = ('X','R','I','G')
POLICY = {'planned':np.array([0,2,3,4,6]),'spread':np.array([0,1,3,5,6])}
P = np.array(list(permutations(range(3))))
D,V,EPS = .38,.16,.020
BLOCKS = 12
METHODS = ('squared','dp','trim_speed','trim_dp','vote','conditional')


def design():
    with np.load('b45/design.npz') as source:
        result = dict(hom=source['hom'],ticks=TICKS,limits=[D,V,EPS],perms=P)
    for family in LAW:
        k = LAW.index('R' if family=='G' else family)
        result[family+'_seed'] = np.stack([77000000+k*100000+j*100+
            np.random.default_rng([45701,k,j]).permutation(20) for j in range(BLOCKS)])
        result[family+'_keep'] = np.stack([np.random.default_rng([45702,k,j]).permutation(20)<18
                                           for j in range(BLOCKS)])
    for rule in ('sharp','endpoint','half'):
        s = schedule(TIMES,3,V,D,EPS,1,0,rule)
        result[rule] = np.array(s['indices'])
    np.testing.assert_array_equal(result['sharp'],TICKS[POLICY['planned']])
    return result


def file(law,j):
    return ROOT/'bank'/f'{law}{j:02d}.npz'


if __name__=='__main__':
    np.savez_compressed(ROOT/'design.npz',**design())
