"""Exact local identifiability examples. No evaluation samples or fitted parameters."""
from fractions import Fraction as F
from collections import Counter
from math import sqrt,erfc


def ring(h):
    # Pixel center at (0,0), transition band 5-h/2 < r < 5+h/2.
    assert 0<h<=1
    pts=[(x,y) for x in range(-6,7) for y in range(-6,7)
         if (5-h/2)**2<x*x+y*y<(5+h/2)**2]
    counts=Counter((x+y)%2 for x,y in pts)
    assert pts and len(pts)==counts[0]+counts[1]
    n=len(pts)
    def mass(k,parity):
        return sum(F((x*x,x*y,y*y)[k],x*x+y*y) for x,y in pts if (x+y)%2==parity)
    for p in [0,1]:
        assert mass(0,p)==mass(2,p)==F(counts[p],2) and mass(1,p)==0
    contrast=F(counts[0]-counts[1],n)
    best=F(n,2)/(h*h)
    info=best*(1-contrast**2)
    # A rational unit velocity and direct squared norm of the residual.
    score=sum(((1-2*((x+y)%2)-contrast)*(3*x+4*y)/(5*h))**2/(x*x+y*y) for x,y in pts)
    assert info==score
    print('width',h,'n_even',counts[0],'n_odd',counts[1],
          'retained fraction',1-contrast**2,'energy',info)
    return info


def demo():
    assert ring(F(1,10))==0
    info=ring(F(1))
    assert info==F(80,7)
    # Two otherwise matched disks with opposite directions.
    # An unknown common chromatic translation cancels in their difference.
    shift=F(7,20)
    drift=F(1,40)
    x=shift+drift
    y=shift-drift
    assert (x-y)/2==drift and (x+y)/2==shift
    for a in [F(0),F(1,3),F(2,3),F(1)]:
        power=2*info*(drift*a)**2
        risk=.5*erfc(sqrt(float(power))/(2*sqrt(2)*.04))
        print('modulation',a,'ideal local equal-prior error',round(risk,6))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    demo()
