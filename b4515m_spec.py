"""B45.15m design frozen for all camera-side predictions."""
from b4515j_spec import (DEVELOPMENT,DEV,ALL,SELECT,INDEX,H,DELTA,RATE,LAWS,DP,LEARN,Q,
                         CLOCKS,digest,load,useful)
from b4515k_spec import PAIRS,BLIND
from b4515l_spec import ROOT as PRIOR,PREV,FIT as L_FIT
from b4515m_develop import ROOT
from b4515m_field import TYPES
from b4515g_policy import METHODS

FIT='b173224b666a53b859ab64d151b3f9e5acfb7ff15dfd29578f82cec1e2115eb7'
N,SHARD=960,40
STATES={'C':(0,0),'J':(0,1)}
EXPOSURE=['W','L']
PHYSICAL=len(EXPOSURE)*len(STATES)*len(LAWS)*len(CLOCKS)*len(TYPES)
CONDITIONS=[k+f+s+a for k in LAWS for f in TYPES for s in STATES for a in EXPOSURE]
assert len(METHODS)==111 and all(k in METHODS for k in [DP,LEARN,BLIND])
WHOLE=['raw_between16','balance_between16','fisher16','linear','mix','instant']
MAIN='shared_logit48'
SAME=['raw_logit48','balance_logit48']+['shared_'+k for k in
       ['mean','median','plane13','weighted','fisher16','fisher48','view0','view1']]
ACTIVE={'W':list(CLOCKS)+WHOLE,'L':list(CLOCKS)+[MAIN]+SAME}
CHOICES={k:v+['oracle'] for k,v in ACTIVE.items()}


def tests():
    # Compare fixed choices using a common DP unless explicitly testing the decoder.
    for family,controls in [('system',WHOLE),('same',SAME),('classical',['balance_between16','linear'])]:
        for name in controls:
            for field in TYPES:
                for pop in PAIRS:
                    left='shared_fisher48' if family=='classical' else MAIN
                    right='L' if family=='same' else 'W'
                    yield family,pop,'identity',field,'L',left,DP,field,right,name,DP
    for test in [DP,BLIND]:
        for field in TYPES:
            for pop in PAIRS:
                yield 'decoder',pop,'identity',field,'L',MAIN,LEARN,field,'L',MAIN,test
    for field in TYPES:
        for pop in PAIRS:
            yield 'ordering',pop,'timing',field,'L',MAIN,'',field,'U',MAIN,''
    for unit in ('timing','identity'):
        for pop in PAIRS:
            rule=DP if unit=='identity' else ''
            yield 'geometry',pop,unit,'R','L',MAIN,rule,'T','L',MAIN,rule


TESTS=list(tests())
assert len(TESTS)==len(set(TESTS))==130
assert PHYSICAL==144 and len(CONDITIONS)==48
assert all(len(set(v))==len(v) for v in CHOICES.values())


def bank(k,j):
    return ROOT/'bank'/f'{k}_{j:02d}.npz'


def potential(k):
    return ROOT/(k+'_potential.npz')


def label(k):
    return ROOT/(k+'_labels.npz')
