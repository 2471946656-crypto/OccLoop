"""Causal B45.19e optical residuals. No truth, fault, future image or reply inputs."""
import numpy as np
from b4519d_features import RATE, EYE, fold

CUTS = ((4, 8, 12, 20, 35), (6, 15, 35), (50, 90, 120), (8,))
DIMS = tuple(len(c)+1 for c in CUTS)
NBINS = int(np.prod(DIMS))


def features(turn, speed, entry, current, polarity, optical):
    n = len(speed)
    if (turn.shape != (n, 2) or entry.shape != (n, 2, 8) or current.shape != entry.shape
            or np.shape(polarity) != (n,) or not np.isin(polarity, [-1, 1]).all()):
        raise ValueError('Expected aligned stereo measurements and nominal exposure signs')
    ref = entry[..., 0]+(entry[..., 1:]*optical['still']).sum(-1)
    a = optical['moving']
    observed = current[..., 0]+(current[..., 1:]*a[:-1]).sum(-1)
    positive = fold((observed-ref)*np.where(speed < 0., -1., 1.)[:, None])
    rate = (positive.mean(1)/.358).clip(.72, RATE)
    shift = (a[-1]*.1875*.021*rate*polarity)[:, None]*EYE
    pair = positive[:, None]+shift[:, None]*np.array([1., -1.])[None, :, None]
    peak = .358*RATE
    low, high = pair.min(2), pair.max(2)
    g = np.maximum.reduce([.5*(high-low), .358*.72-low, high-peak])
    d = np.maximum.reduce([.358*np.pi/1.896-pair, pair-peak, np.zeros_like(pair)])
    values = np.stack([g, d.min(2), d.max(2), np.maximum(0., low-peak)], 2).min(1)
    if not np.isfinite(values).all() or not np.isfinite(turn).all() or not np.isfinite(speed).all():
        raise ValueError('Nonfinite optical measurement')
    return (turn >= 0.).all(1), np.rint(values*1.e6).astype('i4')


def cells(values):
    if values.ndim != 2 or values.shape[1] != 4 or (values < 0).any():
        raise ValueError('Invalid risk features')
    coords = [np.searchsorted(np.array(c)*1000, v, side='right')
              for c, v in zip(CUTS, values.T, strict=True)]
    return np.ravel_multi_index(coords, DIMS)
