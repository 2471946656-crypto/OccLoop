"""Rebuild illustrative *post-score* angles from public packets and verify each line."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'speed'
T=np.array([-1,-.75,-.5,-.25,0,.75,1.,1.25,2.])


def axis(x):
    v=x[:,1]-x[:,0]
    return v[:,0]+1j*v[:,1]


def example(x,actual,code,law):
    z=axis(x)
    for j in range(3,-1,-1):
        if (z[j]*z[j+1].conjugate()).real<0:
            z[j]=-z[j]
    skip=5+int(code)//8
    idx=np.delete(np.arange(9),skip)
    keep=z[idx]
    keep[5:]*=[-1 if code&k else 1 for k in (4,2,1)]
    p=np.unwrap(np.angle(keep))
    p-=p[4].copy()
    e=np.arcsin(.04/np.abs(keep))
    s=T[idx] if law==1 else -abs(T[idx])
    # Fit a witness at the center of the feasible slope and phase intervals.
    slow,fast=-1.70,1.70
    for j in range(8):
        for k in range(8):
            if s[j]==s[k]:
                assert abs(p[j]-p[k])<=e[j]+e[k]+1.e-9
            elif s[j]<s[k]:
                slow=max(slow,(p[k]-p[j]-e[k]-e[j])/(s[k]-s[j]))
                fast=min(fast,(p[k]-p[j]+e[k]+e[j])/(s[k]-s[j]))
    assert slow<=fast+1.e-9
    w=(slow+fast)*.5
    intercept=p-w*s
    c=(max(intercept-e)+min(intercept+e))*.5
    fit=c+w*(T if law==1 else -abs(T))
    assert (abs(fit[idx]-p)<=e+3.e-9).all()
    clean=axis(actual)
    if (clean[4]*z[4].conjugate()).real<0:
        clean=-clean
    # Both curves use the measured entrance direction as zero.
    a=np.unwrap(np.angle(clean))
    a=a-a[4]+np.angle(clean[4]/z[4])
    return dict(path=int(code),law=law,skip=skip,times=T.tolist(),angle=p.tolist(),error=e.tolist(),
                history=a.tolist(),fit=fit.tolist(),low=float(slow),high=float(fast),
                exit=int((clean[-1]*z[-1].conjugate()).real<0))


def build():
    report=json.loads((ROOT/'results.json').read_bytes())
    policies=report['methods']
    with (ROOT/'counterexamples.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    cases=[]
    for family in 'JBSL':
        with np.load(ROOT/(family+'_potential.npz')) as d,np.load(ROOT/(family+'_labels.npz')) as y:
            v={**dict(d),**dict(y)}
        requests=[(int(r['seed']),0) for r in rows if r['family']==family]
        if family=='L':
            # First released L1 case where both parents would miss with an honest reply.
            a=v['decisions'][:,1:,0,:,0]
            y=v['truth'][:,1:,0]
            miss=(a[...,policies.index('pair')]!=y)&(a[...,policies.index('local')]!=y)
            first=np.argwhere(miss & v['keep'][:,None] & (v['advice'][:,1:,0,2]==y))[0]
            requests=[(int(v['seed'][first[0]]),int(first[1])+1)]
        raw=[]
        for k in range(8):
            with np.load(ROOT/'bank'/f'{family}_{k:02d}.npz') as f:
                raw.extend(f['actual'][:,0])
        for seed,j in requests:
            i=int(np.flatnonzero(v['seed']==seed)[0])
            key=(i,j,0)
            y=int(v['truth'][key])
            reply=int(v['advice'][key][2])
            assert reply>=0 and (reply==y)==(family=='L')
            support=v['support'][key]
            paths=[]
            for flag in (1,2):
                for code in np.flatnonzero(support&flag):
                    z=example(v['center'][key],raw[i],code,flag)
                    assert z.pop('exit')==y and code%2==reply
                    paths.append(z)
            assert paths
            par=[int(v['decisions'][key][policies.index(n),0]) for n in ('pair','local')]
            cases.append(dict(family=family,seed=seed,released=bool(v['keep'][i]),fault=int(v['fault'][key]),
                              mask=int([0,1,2,4,8][j]),truth=y,advice=reply,parents=par,paths=paths))
    assert len(cases)==47 and sum(q['released'] for q in cases)==40
    return cases


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Enable assertions. --write in a reproduction copy generates the file.')
    cases=build()
    src=(ROOT/'cases.tmpl').read_text(encoding='utf-8')
    assert src.count('__CASES__')==1
    out=src.replace('__CASES__',json.dumps(cases,separators=(',',':'),allow_nan=False)).encode('utf-8')
    path=ROOT/'cases.html'
    if sys.argv[1:]:
        path.write_bytes(out)
    assert path.read_bytes()==out
    print(len(cases),'cases and',sum(len(q['paths']) for q in cases),'checked witnesses')


if __name__=='__main__':
    main()
