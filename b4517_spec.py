"""B45.17. Confirmatory experiment on new stereo packets with an unchanged development gate."""
from b4515j_spec import (DEVELOPMENT,DEV,ALL,SELECT,INDEX,H,DELTA,RATE,LAWS,DP,LEARN,Q,
                         CLOCKS,digest,load,useful)
from b4515k_spec import PAIRS,BLIND
from b4515l_spec import PREV
from b4515m_spec import FIT as PARENT
from b4517_develop import ROOT
from b4517_memory import OPTIONS
from b4515g_policy import METHODS

FIT='a6883c10ae8428dcdb9f6376592494512961b43e7c6ebe112165d5a046d34277'
ROUTE='memory'
assert ROUTE in ('paired','memory')
N,SHARD=960,40
STATES={'C':(0,0),'J':(0,1)}
TYPES=['G','T','X','H']
EXPOSURE=['W','L']
PHYSICAL=len(EXPOSURE)*len(STATES)*len(LAWS)*len(CLOCKS)*len(TYPES)
CONDITIONS=[k+f+s+a for k in LAWS for f in TYPES for s in STATES for a in EXPOSURE]
assert len(METHODS)==111 and all(k in METHODS for k in [DP,LEARN,BLIND])
WHOLE=['balance_between16','balance_logit48','fisher16','linear','mix','instant']
MAIN=ROUTE+'_logit48'
MEMORY=[k+'_logit48' for k in OPTIONS if k!=ROUTE]
CLASSIC=[ROUTE+'_'+k for k in ('mean','median','plane13','weighted','fisher16','fisher48')]
VIEWS=[ROUTE+'_'+k for k in ('view0','view1')]
SAME=MEMORY+CLASSIC+VIEWS
ACTIVE={'W':list(CLOCKS)+WHOLE,'L':list(CLOCKS)+[MAIN]+SAME}
CHOICES={k:v+['oracle'] for k,v in ACTIVE.items()}
TARGET=['T','X'] if ROUTE=='paired' else ['T']
FLAT='paired_logit48'


def tests():
    for family,controls in [('system',WHOLE),('memory',MEMORY),('model',CLASSIC+VIEWS),
                            ('classical',['balance_between16','linear'])]:
        for name in controls:
            for field in TYPES:
                for pop in PAIRS:
                    left=ROUTE+'_fisher48' if family=='classical' else MAIN
                    right='L' if family in ('memory','model') else 'W'
                    yield family,pop,'identity',field,'L',left,DP,field,right,name,DP
    for test in [DP,BLIND]:
        for field in TYPES:
            for pop in PAIRS:
                yield 'decoder',pop,'identity',field,'L',MAIN,LEARN,field,'L',MAIN,test
    for field in TYPES:
        for pop in PAIRS:
            yield 'ordering',pop,'timing',field,'L',MAIN,'',field,'U',FLAT,''
    for policy in [MAIN,'current_logit48','plug_logit48',ROUTE+'_fisher48']:
        for field in ('X','H'):
            for unit,rule in [('timing',''),('identity',DP)]:
                for pop in PAIRS:
                    yield 'history',pop,unit,'T','L',policy,rule,field,'L',policy,rule
    for name in ['current_logit48','plug_logit48',ROUTE+'_fisher48']:
        for field in TYPES:
            for pop in PAIRS:
                yield 'clock',pop,'timing',field,'L',MAIN,'',field,'L',name,''


TESTS=list(tests())
assert len(TESTS)==len(set(TESTS))==272
assert PHYSICAL==192 and len(CONDITIONS)==64
assert all(len(set(v))==len(v) for v in CHOICES.values())


def bank(k,j):
    return ROOT/'bank'/f'{k}_{j:02d}.npz'


def potential(k):
    return ROOT/(k+'_potential.npz')


def label(k):
    return ROOT/(k+'_labels.npz')
