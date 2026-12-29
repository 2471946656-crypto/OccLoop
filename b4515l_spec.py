"""B45.15l preregistered treatment, policy and test order."""
from b4515j_spec import (DEVELOPMENT,DEV,ALL,SELECT,INDEX,H,DELTA,RATE,LAWS,DP,LEARN,Q,
                         CLOCKS,digest,load,useful)
from b4515k_spec import ROOT as PRIOR,STATES,GROUP,PAIRS,BLIND,ACTIVE as OLD
from b4515l_develop import ROOT,ARMS
from b4515l_policy import MAIN,NAMES

FIT='75393313cac14b60290565e2c1e999db31f499ca0f1cbeec067cc0c817f1f123'
PREV='dad3e690ff18c8ad12defe3ccf287c0960158906f4f99edf46973d6c7fe59248'
N,SHARD=880,40
EXPOSURE={'W':'whole','M':'mosaic'}
# W uses the legacy 'fisher16' name for cross-view angles, 'local_fisher16' for the new statistic.
ACTIVE={'W':list(OLD)+[('local_'+k if k in OLD else k) for k in NAMES],'M':list(CLOCKS)+NAMES}
CHOICES={k:v+['oracle'] for k,v in ACTIVE.items()}
EXT=['between16','fisher16','linear','mix','instant']
PHYSICAL=2*len(STATES)*len(LAWS)*len(CLOCKS)
CONDITIONS=[k+s+a for k in LAWS for s in STATES for a in EXPOSURE]


def contrasts():
    for b in EXT:
        for state in (['all',*STATES] if b in ('between16','linear','mix') else ['all']):
            yield 'identity',state,'M',MAIN,DP,'W',b,DP
    for b in NAMES:
        if b!=MAIN:
            yield 'identity','all','M',MAIN,DP,'M',b,DP
    for b in ['between16','linear']:
        yield 'identity','all','M','fisher48',DP,'W',b,DP
    for b in [DP,BLIND]:
        yield 'identity','all','M',MAIN,LEARN,'M',MAIN,b
    yield 'timing','all','M',MAIN,'','U',MAIN,''


TESTS=[(pop,*row) for row in contrasts() for pop in PAIRS]
assert len(TESTS)==len(set(TESTS))==64 and PHYSICAL==96
assert all(len(set(v))==len(v) for v in CHOICES.values())


def bank(k,j):
    return ROOT/'bank'/f'{k}_{j:02d}.npz'


def potential(k):
    return ROOT/(k+'_potential.npz')


def label(k):
    return ROOT/(k+'_labels.npz')
