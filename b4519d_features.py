"""Eight local photometric axis estimates. No image-bank, schedule or label inputs."""
import numpy as np

RATE = np.pi/1.864
LAG = .1875*.021*RATE
EYE = np.array([1., -1.])


def fold(x):
    return (x+np.pi/2.) % np.pi-np.pi/2.


def axis(x):
    delta = x[..., 1, :]-x[..., 0, :]
    return np.arctan2(delta[..., 1], delta[..., 0])


def camera(gray, hom):
    """Per camera and exposure. First column is an angle. Seven columns are offsets."""
    n = len(gray)
    if gray.dtype != np.uint8 or gray.shape != (n, 120, 160) or hom.shape != (n, 3, 3):
        raise ValueError('Need grayscale views and their nominal planar maps')
    row, j, k = np.nonzero(gray > 7)
    def total(z):
        return np.bincount(row, z, minlength=n)
    inv = np.linalg.inv(hom)
    def linear(i):
        return inv[row, i, 0]*k+inv[row, i, 1]*j+inv[row, i, 2]
    d = linear(2)
    x, y = linear(0)/d, linear(1)/d
    area = abs(np.linalg.det(inv))[row]/abs(d)**3
    value = gray[row, j, k].astype(float)-7.
    mass = value*area
    weight = total(mass)
    if (weight <= 0.).any():
        raise ValueError('Missing silhouette')
    u = x-(total(mass*x)/weight)[row]
    v = y-(total(mass*y)/weight)[row]
    theta = .5*np.arctan2(total(2*mass*u*v), total(mass*(u*u-v*v)))
    side = 2*row+(u*np.cos(theta)[row]+v*np.sin(theta)[row] > 0.)
    def orientation(level):
        def pair(z):
            return np.bincount(side, z, minlength=2*n).reshape(n, 2)
        w = area*level
        size = pair(w)
        if (size <= 0.).any():
            raise ValueError('Missing lobe')
        a, b = pair(w*x)/size, pair(w*y)/size
        return np.arctan2(b[:, 1]-b[:, 0], a[:, 1]-a[:, 0])
    z = value/(total(mass*value)/weight)[row].clip(min=1.)
    theta = np.column_stack([orientation(v) for v in
                             (z, np.sqrt(z), z*z, np.maximum(0., z-.15),
                              z.clip(max=.8), (z > .55).astype(float),
                              ((z-.15)/.60).clip(0., 1.), ((z-.45)/.55).clip(0., 1.))])
    theta[:, 1:] = fold(theta[:, 1:]-theta[:, :1])
    if not np.isfinite(theta).all():
        raise ArithmeticError('Nonfinite orientation')
    return theta


def stereo(gray, maps):
    n = len(gray)
    if gray.shape != (n, 2, 120, 160) or maps.shape != (n, 2, 3, 3):
        raise ValueError('One map per exposure and camera required')
    return camera(gray.reshape(2*n, 120, 160), maps.reshape(2*n, 3, 3)).reshape(n, 2, 8)
