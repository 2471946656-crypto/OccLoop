"""Independent scalar-exposure calculation. No simulator or outcome data, standard library only."""
from cmath import phase,exp
from math import log
from fractions import Fraction


def theta(q):
    return 2*phase(sum((40+9*k)*exp(1j*k*q/8) for k in range(-4,5)))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    moments=[sum(Fraction(40+9*k,360)*Fraction(k,8)**j for k in range(-4,5)) for j in range(3)]
    var=moments[2]-moments[1]**2
    assert moments==[1,Fraction(3,16),Fraction(5,48)] and var==Fraction(53,768)
    qmax=Fraction(11,10)*Fraction(22,1000)
    cap=qmax*Fraction(11,16)
    v=var*qmax**2
    bound=cap*v/(3*(1-v/2))
    assert bound<Fraction(225,10**9)
    for j in range(10001):
        q=.016+(.0242-.016)*j/10000
        assert abs(theta(q)-.375*q)<float(bound)
    q=.021*1.05
    beta=theta(q)/2
    assert .004<=beta<=.008
    # A stopped early exposure with +beta matches a moving late exposure with -beta.
    assert abs((theta(0)+beta)-(theta(q)-beta))<1.e-16
    print('Coincident angle difference (rad)',beta)
    print('Absolute approximation bound (rad)',float(bound))
    # Integral of (v*lag-t)_+ for v uniform on [.8,1.1] and lag uniform on [a,b].
    a,b,t,v=.0075,.00825,.008,1.1
    assert .8*b<t<v*a
    e=(v**2*(b*b-a*a)/4-v*t*(b-a)+t*t*log(b/a)/2)/((b-a)*.30)
    assert .00644<e/.016<.00645
    lo,hi=[(e+i*float(bound))/.016 for i in (-1,1)]
    assert .006432<lo<hi<.006461
    print('Ideal scalar timing risk bounds in J (percent)',100*lo,100*hi)
    # Midpoint quadrature cross-check. This is not the derivation of the interval.
    samples=200
    risk=sum(max(0.,theta((.8+.3*(i+.5)/samples)*(.020+.002*(j+.5)/samples))-t)
             for i in range(samples) for j in range(samples))/(samples*samples*.016)
    assert lo<risk<hi
    print('Independent quadrature (percent)',100*risk)


if __name__=='__main__':
    main()
