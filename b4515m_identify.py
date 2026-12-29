"""Numerical checks for the local two-disc model. No data, thresholds, or fitted models."""
from fractions import Fraction as Q
import numpy as np


def project(x,z):
    return x-z@np.linalg.lstsq(z,x,rcond=None)[0]


def coupled(rng,weak=1.):
    z=[rng.normal(size=(k,3)) for k in [37,25]]
    rows=[rng.normal(size=(len(a),2)) for a in z]
    rows[1]*=weak
    d=rng.normal(size=(2,2))
    a=[project(v,t) for v,t in zip(rows,z,strict=True)]
    v=sum(np.linalg.inv(h.T@h) for h in a)
    effect=d[0]-d[1]
    target=effect@np.linalg.solve(v,effect)
    b=np.zeros((62,8))
    b[:37,:3]=z[0]
    b[37:,3:6]=z[1]
    b[:,6:]=np.vstack(rows)
    q=np.hstack([h@r for h,r in zip(rows,d,strict=True)])
    w=project(q,b)
    np.testing.assert_allclose(w@w,target,rtol=1.e-9,atol=1.e-12)
    x=rng.normal(size=8)
    y=q+b@x
    means=[np.linalg.lstsq(h,project(f,t),rcond=None)[0]
           for h,f,t in zip(a,np.split(y,[37]),z,strict=True)]
    np.testing.assert_allclose(means[0]-means[1],effect,rtol=1.e-8,atol=1.e-10)
    return abs(w@w-target)/(1+target)


def identity():
    a=np.array([[1.,-1.],[1.,0.],[2.,3.]])
    for u in [np.array([1.,0.]),np.array([2.,3.])]:
        x=a@u
        z=np.vstack([a,a])
        assert abs(project(np.r_[x,x],z)).max()<1.e-12
        np.testing.assert_allclose(project(np.r_[x,-x],z),np.r_[x,-x],atol=1.e-12)


def exact():
    for x in range(-8,9):
        for y in range(-8,9):
            if x==y==0:
                continue
            r=np.asarray([Q(x),Q(y)],dtype=object)
            direction=np.asarray([-r[1],r[0]],dtype=object)
            for alpha in [Q(1,400),Q(-3,1000)]:
                v=direction*alpha
                radial=r*alpha
                assert direction@radial==0 and radial@radial==v@v
                w=v/2
                matrix=np.outer(w,r)/(r@r)
                assert ((matrix@r)==w).all()
                assert ((-matrix@r+v)==w).all()
                assert (matrix*matrix).sum()==alpha*alpha/4
                # Restrict the unknown gradient to a signed transverse component.
                tangential=np.array([[0,-1],[1,0]],dtype=object)*alpha/2
                assert ((tangential@r)==w).all() and ((-tangential@r+v)==w).all()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    identity()
    exact()
    g=np.random.default_rng(451639)
    print('576 exact examples and 600 random projections, maximum normalized error',
          max(coupled(g,t) for t in [1.,.1,.001] for j in range(200)))
