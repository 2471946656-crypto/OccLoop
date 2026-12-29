"""Audit B45.17 block elimination against direct dense residual minimization."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import json,sys
import numpy as np
from b4517_memory import (AMPLITUDE,RIDGE,OPTIONS,update,prior,readings_at_entry,projected)

ROOT=Path(__file__).resolve().parent/'b45'/'reference'


def exact():
    # Two classes sharing the same reference measurements. A sign can make them identical.
    cases=0
    strict=0
    for a in (Fraction(3,4),Fraction(4,5),Fraction(1)):
        for t1,t2 in product(range(-8,9),repeat=2):
            if t1==t2==0:
                continue
            first=[Fraction(t1,16),Fraction(t2,16)]
            q=[2*z/a for z in first]
            assert [a*z-w for z,w in zip(q,first)]==first
            # Flip the desired motion sign in the second camera only.
            change=[a*q[0],-a*q[1]]
            def error(b):
                return sum((z-k*u)**2 for u,z,k in zip(first,change,b))
            free=min(error(b) for b in product((-2,0,2),repeat=2))
            paired=min(error([b,b]) for b in (-2,0,2))
            assert free==0 and (paired>0)==(t1!=0 and t2!=0)
            strict+=int(paired>0)
            cases+=1
    return dict(exact_twins=cases,strictly_larger_stereo_margin=strict)


def projections(rng):
    peak=0.
    for _ in range(32):
        # Two intensities, four edge widths, two views, two objects.
        dims=(2,2,4,2,2,14)
        a=rng.normal(size=(*dims,3))
        b=rng.normal(size=(*dims,2))
        signals=rng.normal(size=(4,*dims))
        w=rng.uniform(.1,1.,size=dims)
        value,_=projected(a,b,list(signals),w)
        for i,j,k,h in np.ndindex(*dims[:4]):
            key=i,j,k,h
            z=np.zeros((28,8))
            z[:14,:3]=a[key][0]
            z[14:,3:6]=a[key][1]
            z[:,6:]=b[key].reshape(28,2)
            x=signals[(slice(None),*key)].reshape(4,28).T
            s=np.sqrt(w[key].ravel())[:,None]
            design=np.vstack([s*z,np.sqrt(RIDGE)*np.eye(8)])
            obs=np.vstack([s*x,np.zeros((8,4))])
            coeff=np.linalg.lstsq(design,obs,rcond=None)[0]
            expected=x-z@coeff
            peak=max(peak,np.max(abs(value[i,8*j+2*k+h]-expected)).item())
    assert peak<1.e-9
    return peak


def measurements(t):
    H=np.einsum('...ij,...ik->...jk',t,t)
    return dict(H=H[...,:2,:2],z=H[...,:2,2],g=H[...,:2,3],h=H[...,3,3],u=H[...,2,3])


def direct(past,entry,theta,sign,count):
    X=np.concatenate([np.eye(2)*np.sqrt(RIDGE),past[4-count:,:,:2].reshape(-1,2)*sign,
                      entry[:,:2]],axis=0)
    y=np.r_[0.,0.,past[4-count:,:,2].ravel(),entry[:,2]-theta*entry[:,3]]
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    r=y-X@coef
    return r@r


def algebra(rng):
    a=AMPLITUDE
    n=40
    past=rng.normal(size=(4,n,16,15,4))
    entry=rng.normal(size=(n,16,22,4))
    state=None
    for frame in past:
        row=measurements(frame)
        state=update(state,row)
    latest=update(None,row)
    H,z=prior(state)
    flat=past.transpose(1,2,0,3,4).reshape(n,16,-1,4)
    gold=measurements(flat)
    np.testing.assert_allclose(H,gold['H'],atol=1.e-12)
    np.testing.assert_allclose(z,gold['z'],atol=1.e-12)
    e=measurements(entry)
    e['var']=rng.uniform(.2,3.,size=(n,16))
    predictions=readings_at_entry(e,state,latest)
    assert list(predictions)==OPTIONS
    answers={name:np.zeros((n,16,2)) for name in OPTIONS}
    for i,j in product(range(n),range(0,16,2)):
        pair=[]
        for k in [j,j+1]:
            ref=past[:,i,k]
            now=entry[i,k]
            variance=e['var'][i,k]
            q,r=now[:,3],now[:,2]
            hist=ref[:,:,:2].reshape(-1,2)
            y=ref[:,:,2].ravel()
            design=np.vstack([hist,np.eye(2)*np.sqrt(RIDGE)])
            x=np.linalg.lstsq(design,np.r_[y,0.,0.],rcond=None)[0]
            col=now[:,:2].T@q
            direction=np.linalg.lstsq(design.T,col,rcond=None)[0]
            h=q@q
            answers['current'][i,k]=[q@r/h,h/variance]
            answers['plug'][i,k]=[q@(r-now[:,:2]@x)/h,h*h/(h+direction@direction)/variance]
            def costs(s,m):
                return np.array([direct(ref,now,z,s,m) for z in [0.,a,a/2]])
            def read(row):
                l,c,p=row
                power=2*(l+c-2*p)/a**2
                return [.5*a+(l-c)/(2*a*power),power/variance]
            agree=costs(1,4)
            reverse=costs(-1,4)
            power=read(agree)[1]*variance
            for label,row in [('entry_fit',costs(1,0)),('last',costs(1,1)),('memory',agree),
                              ('reversed',reverse),('commit',min([agree,reverse],key=lambda t:t[2]))]:
                answers[label][i,k]=read(row)
            d=np.minimum(agree,reverse)
            answers['profile'][i,k]=[.5*a+(d[0]-d[1])/(2*a*power),power/variance]
            pair.append((np.stack([agree,reverse]),power,variance))
        selected=sum(z/v for z,h,v in pair).argmin(0)
        for k,(r,p,s) in zip([j,j+1],pair):
            c=r[selected[0],0]-r[selected[1],1]
            answers['paired'][i,k]=[.5*a+c/(2*a*p),p/s]
    diffs={}
    for name,x in answers.items():
        result=predictions[name]
        y=x[...,0].clip(-3.,4.)
        p=x[...,1]
        delta=max(np.max(abs(y-result['level'])),np.max(abs(p-result['precision'])))
        assert delta<1.e-8,(name,delta)
        diffs[name]=float(delta)
    return dict(cases=n*16,largest_error=diffs)


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise ValueError('Unexpected argument')
    rng=np.random.default_rng(4517001)
    counts=exact()
    peak=projections(rng)
    checks=algebra(rng)
    results=dict(**counts,projections=1024,largest_projection_error=peak,**checks)
    path=ROOT/'algebra.json'
    if sys.argv[1:] and not path.exists():
        path.write_bytes((json.dumps(results,indent=2)+'\n').encode())
    saved=json.loads(path.read_bytes())
    for label in ('projections','cases',*counts):
        assert results[label]==saved[label]
    assert max(saved['largest_error'].values())<1.e-8 and saved['largest_projection_error']<1.e-9
    print(results)


if __name__=='__main__':
    main()
