"""Exact quantiles of the empirical B45.17 paired-group bootstrap law.

Post-score numerical sensitivity only. The registered 20,000 draws and the
original tests remain intact. Integer arithmetic suffices for every quantile.
"""
from collections import Counter
from itertools import product
from functools import lru_cache
from hashlib import sha256
from math import comb
import json,sys
import numpy as np
from b4517_cloud import ROOT,BOUND,sha
from b4517_review import SCORE
from b4517_tables import write

same=np.testing.assert_array_equal


def polynomial(weights,repeats):
    """All coefficients of (f[0] + f[1] z + ...)^repeats, including the tails."""
    f=[int(x) for x in weights]
    if not f or min(f)<0 or f[0]<=0 or not f[-1] or repeats<1:
        raise ValueError('A nonempty trimmed histogram and a positive number of draws are required')
    n=int(repeats)
    support=[(j,x) for j,x in enumerate(f) if j and x]
    a=[f[0]**n]
    for k in range(1,(len(f)-1)*n+1):
        # Differentiate P=F^n. In F P' = n F' P, isolate the coefficient
        # multiplying k f[0]. Every division is exact, including gaps in support.
        z=sum((((n+1)*j-k)*x)*a[k-j] for j,x in support if j<=k)
        value,rem=divmod(z,k*f[0])
        assert value>=0 and rem==0
        a.append(value)
    total=sum(f)
    s1=sum(j*x for j,x in support)
    s2=sum(j*j*x for j,x in support)
    assert len(a)==(len(f)-1)*n+1 and a[-1]==f[-1]**n
    assert sum(a)==total**n
    assert sum(k*v for k,v in enumerate(a))==n*s1*total**(n-1)
    second=n*s2*total**(n-1)
    if n>1:
        second+=n*(n-1)*s1**2*total**(n-2)
    assert sum(k*k*v for k,v in enumerate(a))==second
    return a


@lru_cache(None)
def quantile(weights,repeats):
    """Smallest lattice value where CDF >= 1/40 or 39/40."""
    mass=polynomial(weights,repeats)
    total=sum(mass)
    cum=0
    ends=[]
    for k,a in enumerate(mass):
        cum+=a
        if not ends and 40*cum>=total:
            ends.append(k)
        if 40*cum>=39*total:
            ends.append(k)
            break
    assert len(ends)==2 and ends[0]<=ends[1]
    return tuple(ends)


def exhaustive():
    count=0
    for n in range(1,6):
        for f in ((1,),(1,1),(3,0,1),(1,3,2),(1,0,0,1,2),(2,0,1,0,1)):
            population=[j for j,x in enumerate(f) for _ in range(x)]
            freq=Counter(map(sum,product(population,repeat=n)))
            exact=polynomial(f,n)
            assert exact==[freq[j] for j in range(n*(len(f)-1)+1)]
            for v,q in zip(quantile(f,n),(1,39)):
                assert 40*sum(exact[:v])<q*sum(exact)<=40*sum(exact[:v+1])
            count+=1
    return count


def verdict(gain,wins,losses,low,high):
    n=wins+losses
    if 2*sum(comb(n,j) for j in range(1+min(wins,losses)))*20*272>=2**n:
        return 'unresolved'
    if gain>0 and wins>losses and low>0:
        return 'better'
    if gain<0 and wins<losses and high<0:
        return 'worse'
    return 'unresolved'


def inputs():
    assert sha(ROOT/'results.json')==SCORE and sha(ROOT/'bound.json')==BOUND
    report=json.loads((ROOT/'results.json').read_bytes())
    with np.load(ROOT/'paired.npz') as f,np.load(ROOT/'design.npz') as g:
        same(f['seed'],g['seed'][g['keep']])
        values=f['baseline_minus_candidate']
    assert values.shape==(272,864) and values.dtype==np.int8
    assert sha256(values.tobytes()).hexdigest()=='1ef35a3dd032937513717b65fb03eb5097aacc8e9c6b448f005ef2026d53ec6d'
    return report,values.astype(int)


def audit():
    report,data=inputs()
    out=[]
    for j,(test,row) in enumerate(zip(report['tests'],data,strict=True)):
        small=int(row.min())
        weights=tuple(int(k) for k in np.bincount(row-small))
        lo,hi=[k+len(row)*small for k in quantile(weights,len(row))]
        gain=int(row.sum())
        wins,losses=int((row>0).sum()),int((row<0).sum())
        assert (gain,wins,losses)==(test['errors'][1]-test['errors'][0],test['wins'],test['losses'])
        status=verdict(gain,wins,losses,lo,hi)
        original='better' if test['passed'] else 'worse' if test['worse'] else 'unresolved'
        n=test['n']
        a,b=test['ci_points']
        out.append(dict(test=j+1,unit=test['unit'],n=n,groups=len(row),minimum=small,
                        frequencies=' '.join(map(str,weights)),net=gain,low=lo,high=hi,
                        low_pp=100*lo/n,high_pp=100*hi/n,original_low_pp=a,original_high_pp=b,
                        original=original,exact_law=status,changed=int(status!=original)))
    return out


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Use assertions and optionally --write')
    examples=exhaustive()
    records=audit()
    write('exact',records,bool(sys.argv[1:]))
    print('B4517_EXACT',json.dumps(dict(exhaustive=examples,tests=len(records),
          changed=[r['test'] for r in records if r['changed']],
          maximum_endpoint_gap_pp=max(abs(r[k]-r['original_'+k]) for r in records for k in ('low_pp','high_pp')),
          decisions=dict(Counter(r['exact_law'] for r in records))),sort_keys=True))


if __name__=='__main__':
    main()
