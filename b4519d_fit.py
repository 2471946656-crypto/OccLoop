"""B45.19d. Estimate shared optical weights and noise moments on historical fit images only."""
import argparse
from itertools import product
import numpy as np
from b4518_core import ROOT, REPO, require, digest, dump, scene, LAWS
from b4519d_features import EYE, LAG, stereo, fold, axis

HERE = ROOT/'joint'
PLAN = '5c92672d1b98dafbfe240fbab16bd6a763fa909bb754c65aea16bb216ed4d835'
TRAIN = '570be09dc3c03dd20e2bdbb56e7fb3e15ed44295a35551b7c4dd4f02dfa55fef'
RIDGE = 1.e-6
LIMIT = 1.e-6


def expand(raw, ids):
    """Reconstruct the two planes stored at each selected bank location."""
    cuts = np.r_[0, raw['counts'].ravel().cumsum(dtype='i8')]
    gray = np.zeros((len(ids)*2, 19200), 'u1')
    for row, k in enumerate((2*ids[:, None]+np.arange(2)).ravel()):
        s = slice(cuts[k], cuts[k+1])
        gray[row, raw['index'][s]] = raw['pixels'][s]
    return gray.reshape(-1, 2, 120, 160)


def examples(raw, early):
    def target(i, rig, world, tick):
        base = axis(raw['actual'][i, world, tick])
        shift = (rig*raw['beta'][i])[:, None]*EYE/2
        return base[:, None]+shift
    i, rig = np.indices((40, 2)).reshape(2, -1)
    end = raw['entry'][i, rig] if early else expand(raw, raw['link'][i, rig, 0, 0, 5])
    fixed = stereo(end, raw['hom'][i])
    tilt = (rig*raw['beta'][i])/2
    y0 = fold(target(i, rig, 0, 4 if early else 10)-fixed[..., 0])
    i, rig, order, world = np.indices((40, 2, 2, 2)).reshape(4, -1)
    t = 5 if early else 9
    ids = raw['link'][i, rig, order, world, t-5]
    moving = stereo(expand(raw, ids), raw['hom'][i])
    y1 = fold(target(i, rig, world, t)-moving[..., 0])
    spin = raw['parameters'][i, 2]*raw['parameters'][i, 3]*(1-2*world)
    lag = (spin*raw['polarity'][i, t]*(1-2*order))[:, None]*LAG*EYE
    return (fixed[..., 1:], y0, np.concatenate([moving[..., 1:], lag[..., None]], 2), y1, tilt)


def estimate(x, y):
    features, target = x.reshape(y.size, -1), y.ravel()
    gram = features.T@features + len(target)*RIDGE*np.eye(features.shape[1])
    return np.linalg.solve(gram, features.T@target)


def model(x0, y0, x1, y1, rig, learned):
    if learned:
        w0, w1 = estimate(x0, y0), estimate(x1, y1)
    else:
        w0 = np.eye(7)[3]
        w1 = np.r_[w0, -1.]
    e0, e1 = y0-x0@w0, y1-x1@w1
    def variance(z):
        return max(float(np.mean(z*z)), LIMIT)
    return dict(still=w0.tolist(), moving=w1.tolist(), reference=variance(e0.mean(1)),
                view=variance(e1), solo=variance(e0), tilt=float(np.mean(rig**2)))


def build():
    if not __debug__ or digest(HERE/'plan.md') != PLAN or require('train') != TRAIN:
        raise ValueError('Original plan and historical fit manifest required')
    arrays = [examples(scene('fit', law, j), law[0] == 'F')
              for law, j in product(LAWS, range(12))]
    x0, y0, x1, y1, tilt = [np.concatenate(a) for a in zip(*arrays, strict=True)]
    assert x0.shape == (3840, 2, 7) and x1.shape == (15360, 2, 8)
    assert max(abs(y0).max(), abs(y1).max()) < np.pi/4
    data = dict(plan=PLAN, train=TRAIN, groups=480, still=y0.size, moving=y1.size,
                ridge=RIDGE, minimum=LIMIT,
                files={s:digest(REPO/s) for s in ['b4519d_features.py', 'b4519d_fit.py']})
    for name in ['Joint', 'Cap']:
        data[name] = model(x0, y0, x1, y1, tilt, name == 'Joint')
    dump(HERE/'weights.json', data)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['fit', 'repeat'])
    args = ap.parse_args()
    if (HERE/'weights.json').exists() != (args.command == 'repeat'):
        raise ValueError('Use fit once, then repeat for byte verification')
    build()
    print('JOINT_WEIGHTS', digest(HERE/'weights.json'))
