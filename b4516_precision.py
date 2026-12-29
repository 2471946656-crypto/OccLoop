"""Numerical diagnosis of the non-reproducible geometry-only forced decision.

No change to the committed decisions or to the physical masks. Enumerate the
unrounded residual before adding the very large per-edge violation penalty.
"""
from pathlib import Path
import numpy as np
from math import atan2,ulp
from fractions import Fraction as Q
from itertools import product
from hashlib import sha256
import sys,json

ROOT=Path(__file__).resolve().parent/'b45'/'bursts'/'trial'
BOUND='01221876fac4eaacf969add5c9f3892067c0b66fd76131e7c7aefc60910c8ebe'
SCORE='f843b4bb28bf428ef12dba2ed1f90796b648fe4287e6fddeec3f1ad7a3d86a4a'
G=295
SEED=1467701401


def verified(name,digest):
    p=ROOT/name
    assert sha256(p.read_bytes()).hexdigest()==digest
    if name.endswith('json'):
        return json.loads(p.read_bytes())
    with np.load(p) as f:
        return dict(f)


def directions(centers):
    return [complex(x,y) for x,y in centers[:,1]-centers[:,0]]


def step(z,w,bit):
    u=z.conjugate()*w*(1-2*bit)
    return Q(atan2(u.imag,u.real))


def enumerate_routes(centers):
    # Turn the rounded atan2 of each pair into an exact rational. All subsequent
    # arithmetic (time differences, rates, squared energies, sums) stays rational.
    v=directions(centers)
    t=[Q(x,200) for x in [-50,0,100,125,150,250,275,300,400]]
    z=(v[0].conjugate()*v[1])**2
    past=max(-Q(17,10),min(Q(17,10),Q(atan2(z.imag,z.real))*2))
    best=[None,None]
    second=[None,None]
    tried=0
    for ignore in [None,2,3,4,5,6,7]:
        take=[i for i in range(1,9) if i!=ignore]
        dt=[t[j]-t[i] for i,j in zip(take,take[1:])]
        edge=[[step(v[i],v[j],k) for k in range(2)] for i,j in zip(take,take[1:])]
        for bits in product([0,1],repeat=len(dt)):
            tried+=1
            angle=[p[z] for p,z in zip(edge,bits)]
            fault=sum(abs(a)>x*Q(17,10)+Q(24,100)+Q(1,10**11) for a,x in zip(angle,dt))
            rate=[a/x for a,x in zip(angle,dt)]
            energy=sum(s*s*x for s,x in zip(rate,dt))
            for a,b,x,y in zip([past]+rate[:-1],rate,[Q(1,4)]+dt[:-1],dt):
                energy+=Q(8,25)*(a-b)**2/(x+y)
            parity=sum(bits)%2
            row=(fault,energy,-1 if ignore is None else ignore,bits)
            if best[parity] is None or row<best[parity]:
                second[parity]=best[parity]
                best[parity]=row
            elif second[parity] is None or row<second[parity]:
                second[parity]=row
    def show(row):
        return dict(violations=row[0],residual=float(row[1]),drop_index=row[2],flips=row[3])
    assert tried==512
    assert best[0][0]==best[1][0]==1
    return dict(routes=tried,best=list(map(show,best)),runner_up=list(map(show,second)),
                lower=int(best[1]<best[0]),delta=float(best[0][1]-best[1][1]))


def audit():
    target=verified('results.json',SCORE)
    lock=verified('bound.json',BOUND)
    assert target['lock']==BOUND and lock['policies'][0]=='geometry_dp'
    g=verified('design.npz',lock['sha256']['design.npz'])
    p=verified('L_potential.npz',lock['sha256']['L_potential.npz'])
    y=verified('L_labels.npz',target['hashes']['L_labels.npz'])
    assert g['seed'][G]==SEED and g['keep'][G]
    idx=G,1,1,3
    for k in ('center','rate','answer','scores'):
        np.testing.assert_array_equal(p[k][idx][0],p[k][idx][1])
    assert not p['feasible'][idx].any() and not p['pairwise'][idx].any()
    assert (p['answer'][idx][:,0]==1).all() and set(y['truth'][idx])=={0,1}
    assert y['different_pixels'][idx]==0
    raw=p['scores'][idx][0,0]
    a=enumerate_routes(p['center'][idx][0])
    assert raw[0]-raw[1]==ulp(1.e12)
    return dict(score=SCORE,bound=BOUND,seed=SEED,group_index=G,condition='L_degraded_W_spread6',
                method='geometry_dp',spacing=ulp(1.e12),frozen=raw.tolist(),separate=a)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in [[],['--write']]:
        raise ValueError('Keep assertions and restrict --write to first generation')
    report=audit()
    data=(json.dumps(report,indent=2)+'\n').encode()
    p=ROOT.parent/'precision.json'
    if sys.argv[1:] and not p.exists():
        p.write_bytes(data)
    archive=json.loads(p.read_bytes())
    now=json.loads(data)
    for key in ('best','runner_up'):
        for old,new in zip(archive['separate'][key],now['separate'][key]):
            assert abs(old['residual']-new['residual'])<1.e-10
            old['residual']=new['residual']
    assert abs(archive['separate']['delta']-now['separate']['delta'])<1.e-10
    archive['separate']['delta']=now['separate']['delta']
    assert archive==now
    print(report)
