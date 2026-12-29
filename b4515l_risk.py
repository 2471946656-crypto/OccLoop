"""Supplementary group-level coverage and exclusion counts. No new policies or tuning."""
import csv,io,json
from hashlib import sha256
from pathlib import Path
from math import expm1,log,comb
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'mosaic'
SCORE='35ed024e1153d338f2f015c4bc78181f0c4b25715e0d3cc66345e1454214a1c8'


def upper(fail,n):
    if not n:
        return None
    if fail==0:
        return -expm1(log(.05)/n)
    if fail==n:
        return 1.
    a,b=0.,1.
    for _ in range(62):
        p=(a+b)/2
        if sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(fail+1))>.05:
            a=p
        else:
            b=p
    return b


def summarize():
    assert __debug__
    data=(ROOT/'results.json').read_bytes()
    assert sha256(data).hexdigest()==SCORE
    doc=json.loads(data)
    with np.load(ROOT/'design.npz') as f:
        keep=f['keep']
    n=int(keep.sum())
    assert n==792
    table=[['conditions','groups','packets','singletons','unresolved','empty','lost','lost_groups',
            'upper_group_pct','groups_with_singleton','groups_with_false_singleton','upper_conditional_pct',
            'forced_dp_errors','errors_without_singleton']]
    variants={'W':'between16','M':'logit48'}
    rows={k:[] for k in ['all96','W','M','W_normal','W_degraded','M_normal','M_degraded']}
    for arm,policy in variants.items():
        col=doc['controllers'][arm].index(policy)
        dp=doc['methods'].index('one_guard_dp')
        for code in ('F','D','FT','DT'):
            for state in 'CSJR':
                k=code+state+arm
                with np.load(ROOT/(k+'_potential.npz')) as f,np.load(ROOT/(k+'_labels.npz')) as t:
                    m=f['mask'][keep]
                    y=t['truth'][keep]
                    a=f['policies'][keep,:,:,dp,0]
                    picks=f['choices'][keep,col]
                    assert m.shape==y.shape==a.shape==(n,3,2)
                    rows['all96'].append((m,y,a))
                    selected=tuple(v[np.arange(n),picks] for v in (m,y,a))
                    rows[arm].append(selected)
                    rows[arm+('_degraded' if code.endswith('T') else '_normal')].append(selected)
    for label,data in rows.items():
        mask,y,estimate=[np.column_stack([row[i].reshape(n,-1) for row in data]) for i in range(3)]
        if not np.isin(mask,[0,1,2,3]).all() or not np.isin(y,[0,1]).all():
            raise ValueError('Invalid physical set or reference')
        singleton=(mask==1)|(mask==2)
        lost=(mask&(1<<y))==0
        fail=int(lost.any(1).sum())
        covered=int(singleton.any(1).sum())
        wrong=int((singleton&lost).any(1).sum())
        err=estimate!=y
        assert not (err&singleton&~lost).any()
        table.append([label,n,mask.size,singleton.sum(),(mask==3).sum(),(mask==0).sum(),lost.sum(),fail,
                      100*upper(fail,n),covered,wrong,'' if not covered else 100*upper(wrong,covered),
                      err.sum(),(err&~singleton).sum()])
    out=io.StringIO()
    csv.writer(out,lineterminator='\n').writerows(table)
    raw=out.getvalue().encode()
    dst=ROOT/'coverage.csv'
    if dst.exists():
        assert raw==dst.read_bytes()
    else:
        dst.write_bytes(raw)
    print(out.getvalue())


if __name__=='__main__':
    summarize()
