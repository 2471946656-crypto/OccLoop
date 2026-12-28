"""Two different numerical checks for the deterministic localization bound."""
from pathlib import Path
import json
import numpy as np

ROOT = Path('b45/noise')


def full_blocks(maximum=64):
    # Build the uneliminated 8-by-8 real symmetric quadratic form on the real and
    # imaginary parts of the two true and two observed scalar endpoints.
    smallest = 1.
    count = 0
    for n in range(2,maximum+1):
        theta = np.pi/n
        s = np.sin(theta)
        angles = np.array([j*np.pi/k for k in range(2,n+1) for j in range(1,k//2+1)])
        x = np.sin(angles)
        for relative in (1.e-5,.02,.10,.30,.5,.75,.95,.999,.999999):
            p = relative/(2*np.cos(theta/2))
            delta = np.arcsin(p*s)
            v = np.cos(delta)
            c = (theta-2*delta)/(2*s)
            a = c/(v*v)
            b = 2*c/(p*v)
            w = 2*c*x
            q = w/np.sin(w)
            m = np.zeros((len(x),8,8))
            # Sine-interpolated physical action, endpoint penalties, observed gap.
            for i in range(4):
                m[:,i,i] = q*np.cos(w)+b*(1-p*p*x*x)
                m[:,4+i,4+i] = b
                m[:,i,i+4] = -b
            m[:,0,2] = m[:,1,3] = -q
            m[:,4,6] = m[:,5,7] = a*(1-np.cos(2*angles))
            m[:,4,7] = a*np.sin(2*angles)
            m[:,5,6] = -a*np.sin(2*angles)
            m += np.triu(m,1).transpose(0,2,1)
            m /= np.abs(m).max((1,2))[:,None,None]
            eig = np.linalg.eigvalsh(m)
            smallest = min(smallest,float(eig[:,0].min()))
            assert eig.min()>=-1.e-12
            count += len(eig)
    return dict(max_n=maximum,matrices=count,minimum_normalized_eigenvalue=smallest)


def high_precision():
    from mpmath import mp
    mp.dps = 90
    worst,match,smallest,count = mp.mpf(1),mp.mpf(0),mp.mpf(1),0
    for n in [*range(2,65),128,256,512,1024,10000]:
        theta = mp.pi/n
        s = mp.sin(theta)
        thresholds = [s,(s+1)/2,mp.mpf(1)]
        if n>2:
            thresholds.append(mp.sin(mp.pi/(n-1)))
        for rel in [mp.mpf('1e-25'),mp.mpf('.1'),mp.mpf('.5'),mp.mpf('.98'),1-mp.mpf('1e-25')]:
            p = rel/(2*mp.cos(theta/2))
            delta = mp.asin(p*s)
            v = mp.cos(delta)
            a = (theta-2*delta)/s
            for x in thresholds:
                w = a*x
                h = v*v-p*p*x*x
                u = (1+h)/v
                diag = mp.cos(w)-p*x*mp.sin(w)*(1+1/h)/v
                y = mp.sin(w)/(2*x*h)
                off2 = 1-4*x*x*y*(1-y)
                determinant = diag*diag-off2
                identity = 2*x*mp.sin(w)/h*(1-p*u*mp.cos(w)-
                           (u*u/2-1)*mp.sin(w)/x)
                match = max(match,abs(identity-determinant))
                worst = min(worst,determinant)
                smallest = min(smallest,diag)
                if x==s:
                    assert abs(determinant)<mp.mpf('1e-60')
                count += 1
    assert min(worst,smallest)>-mp.mpf('1e-60') and match<mp.mpf('1e-60')
    return dict(digits=mp.dps,cases=count,min_det=mp.nstr(worst,10),
                min_diagonal=mp.nstr(smallest,10),max_identity_difference=mp.nstr(match,10))


if __name__=='__main__':
    results = dict(full=full_blocks(),high=high_precision())
    print(results)
    (ROOT/'spectral.json').write_text(json.dumps(results,indent=1)+'\n',encoding='utf8')
