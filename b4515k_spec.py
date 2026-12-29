"""B45.15k common acquisition, analysis and test order."""
from pathlib import Path
import numpy as np
from b4515j_spec import (ROOT as PRIOR, DEVELOPMENT, CALIBRATION as OLDER, DEV, ALL, SELECT,
                         INDEX, H, RATE, DELTA, LAWS, DP, LEARN, Q, CLOCKS, digest, load, useful)

ROOT=Path(__file__).resolve().parent/'b45'/'registration'
KNOWN='f1879197e56629869f82eb5dba4a840a724c6f82b8b0418a2452dfb30e592053'
N,SHARD=800,40
STATES={'C':(0,0),'S':(1,1),'J':(0,1),'R':(1,0)}
WEIGHT=np.array([.45,.45,.05,.05])
SPREAD=.006
GROUP={k:k for k in STATES}
GROUP.update(stable='CS',changes='JR',all='CSJR')
PAIRS={'FD':['F','D'],'T':['FT','DT']}
CONDITIONS=[k+s for k in LAWS for s in STATES]
PHYSICAL=48
BASE=['fisher16','point16','center16','aligned_fit','learned']
CORRECT=['mean','median','plane','fitted']
LATENT=['mix','linear','instant','persistent']
ACTIVE=['N','A','B']+BASE+CORRECT+LATENT
# Diagnostic corrections never enter a causal policy.
DIAG=['true_bias','true_state','oracle']
CHOICES=ACTIVE+DIAG
BLIND='one_blind'
OPPONENTS=['fisher16','mean','median','fitted','linear','instant','persistent']


def contrasts():
    for ref in OPPONENTS:
        for arm in [*STATES,'all']:
            for pop in PAIRS:
                yield pop,arm,'mix',DP,arm,ref,DP
    for ref in ('persistent','linear'):
        for arm in ('changes','stable'):
            for pop in PAIRS:
                yield pop,arm,'mix',DP,arm,ref,DP
    for ref in (DP,BLIND):
        for pop in PAIRS:
            yield pop,'all','mix',LEARN,'all','mix',ref
    for tag,left,right in [('fisher16','C','S'),('fitted','S','R'),('mix','C','S')]:
        for pop in PAIRS:
            yield pop,left,tag,DP,right,tag,DP


TESTS=list(contrasts())
assert len(set(TESTS))==len(TESTS)==88
assert len(CONDITIONS)*len(CLOCKS)==PHYSICAL


def bank(k,j):
    return ROOT/'bank'/f'{k}_{j:02d}.npz'


def potential(k):
    return ROOT/(k+'_potential.npz')


def label(k):
    return ROOT/(k+'_labels.npz')
