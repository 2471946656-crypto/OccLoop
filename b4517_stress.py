"""Post-score empirical sensitivity of a fixed pair of policies to history reversal.

No training. No change to any decision, sample, budget, threshold or label.
One changed group carries both worlds, motions and camera states together.
The adversarial assignment is retrospective, not an achievable predictor.
"""
from fractions import Fraction
from itertools import combinations,product
import numpy as np
import sys
from b4517_review import order,MAIN,DP,ROOT,checked,SCORE,same
from b4517_tables import W,CURRENT,PLUG,FISHER,write

CONTROLS=(CURRENT,PLUG,FISHER,W)
SHIFTS=('H','X','HX')


def bounds(stable,modes):
    """Return integer error savings at each exact number of switched groups."""
    a=np.asarray(stable,dtype=np.int64)
    x=np.array(modes,dtype=np.int64)
    if a.ndim!=1 or x.ndim!=2 or not x.size or x.shape[1]!=len(a):
        raise ValueError('Require one stable vector and one or more complete alternatives')
    d=x-a
    low=np.sort(d.min(0))
    high=np.sort(d.max(0))[::-1]
    base=int(a.sum())
    return base+np.r_[0,low.cumsum()],base+np.r_[0,high.cumsum()]


def knapsack(stable,modes):
    """Independent min/max dynamic program. Consume each group just once."""
    n=len(stable)
    low=[0]
    high=[0]
    for j in range(n):
        stay=int(stable[j])
        changed=[int(m[j]) for m in modes]
        def advance(old,reduce):
            switch=reduce(changed)
            return [stay+old[0]]+[reduce(old[i]+stay,old[i-1]+switch) for i in range(1,j+1)]+[old[j]+switch]
        low,high=advance(low,min),advance(high,max)
    return low,high


def enumerate_small():
    rng=np.random.default_rng(451729)
    for m in [1,2]:
        n=7
        for _ in range(3):
            stable=rng.integers(-8,9,n)
            modes=rng.integers(-8,9,(m,n))
            low,high=bounds(stable,modes)
            for k in range(n+1):
                values=[]
                for idx in combinations(range(n),k):
                    for pattern in product(range(m),repeat=k):
                        x=stable.copy()
                        for i,kind in zip(idx,pattern,strict=True):
                            x[i]=modes[kind,i]
                        values.append(x.sum())
                assert min(values)==low[k] and max(values)==high[k]


def zero_crossing(a,b):
    # A fixed reversal probability independent of the group.
    if a<=0:
        return '0'
    if b>0:
        return ''
    return str(Fraction(int(a),int(a-b)))


def run(create):
    enumerate_small()
    score=checked(ROOT/'results.json',SCORE)
    specs=order()
    with np.load(ROOT/'paired.npz') as f:
        data=f['baseline_minus_candidate'].astype(int)
        seed=f['seed']
    with np.load(ROOT/'design.npz') as f:
        same(seed,f['seed'][f['keep']])
    assert data.shape==(272,864)
    rows,lo,hi=[],[],[]
    for pop in ('FD','T'):
        for reference in CONTROLS:
            def net(field):
                a=[field,'L',MAIN,DP]
                b=[field,'W' if reference==W else 'L',reference,DP]
                j,=[i for i,(_,cohort,unit,l,r) in enumerate(specs)
                    if cohort==pop and unit=='identity' and l==a and r==b]
                item=score['tests'][j]
                assert item['candidate']==a and item['base']==b
                assert data[j].sum()==item['errors'][1]-item['errors'][0]
                return data[j]
            s=net('T')
            for choice in SHIFTS:
                options=[net(k) for k in choice]
                left,right=bounds(s,options)
                low,high=knapsack(s,options)
                same(low,left)
                same(high,right)
                lo.append(left)
                hi.append(right)
                crossing=np.flatnonzero(left<=0)
                k=int(crossing[0]) if len(crossing) else ''
                full=int(left[-1]) if len(choice)==1 else ''
                root=zero_crossing(int(left[0]),full) if len(choice)==1 else ''
                rows.append(dict(cohort=pop,control=reference,allowed=choice,groups=len(s),
                                 stable_net=int(left[0]),all_switched_net=full,
                                 independent_break_even=root,first_nonpositive_k=k,
                                 previous_worst=int(left[k-1]) if k else '',
                                 worst_at_k=int(left[k]) if k!='' else '',
                                 best_at_k=int(right[k]) if k!='' else ''))
    archive=ROOT/'sensitivity.npz'
    values=dict(worst=np.array(lo,'i2'),best=np.array(hi,'i2'),changed=np.arange(865,dtype='i2'))
    assert values['worst'].shape==values['best'].shape==(24,865)
    if create and not archive.exists():
        with archive.open('xb') as f:
            np.savez_compressed(f,**values)
    with np.load(archive) as f:
        assert set(values)==set(f)
        for name,v in values.items():
            same(v,f[name])
    write('sensitivity',rows,create)
    print('B4517_SENSITIVITY',len(rows),2*len(rows)*865)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Enable assertions, optionally use --write')
    run(bool(sys.argv[1:]))
