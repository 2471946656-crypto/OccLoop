"""Estimation and prespecified model selection, with no validation labels or images."""
import argparse
from itertools import product
import numpy as np
import b4518d_score as groups
from unittest.mock import patch
from b4518_core import REPO, digest, dump, load, same
from b4519e_source import HERE, PLAN, FIT, PRIOR, part, setup
from b4519e_bank import sets
from b4519e_meter import NBINS, CUTS, cells
from b4519e_policy import allow, region

TAU = [4, 8, 12, 16, 20, 25, 30, 40, 60, 1000]
DELTA = [0, 6, 12, 18, 25, 35]
PENALTY = [1, 2, 4]


def examples(split):
    records = []
    for k, j, law, path in sets():
        if split != k:
            continue
        data = load(path)
        for name, value in part(k, j, law).items():
            same(data[name], value)
        # Both schedules receive the same channel flip, integrated exactly.
        pair = data['pair'].reshape(-1, 2, 2)
        a, b = pair[:, 0], pair[:, 1]
        def total(z):
            return 19*z[:, 0]+z[:, 1]
        gain, harm = total(~a & b), total(a & ~b)
        same(gain-harm, total(b)-total(a))
        records.append(dict(law=np.full(len(a), FIT.index(law)), z=data['z'].ravel(),
                            x=data['x'].reshape(-1, 4), gain=gain, harm=harm,
                            failed=data['guard'].reshape(-1, 2).any(1)))
    full = {k:np.concatenate([r[k] for r in records]) for k in records[0]}
    n = len(full['z'])//3
    same(np.bincount(full['law']), [n]*3)
    return {k:v[full['z']] for k, v in full.items()}, n, int(full['failed'].sum())


def train():
    fit, n, failures = examples('fit')
    index = fit['law']*NBINS+cells(fit['x'])
    def count(x):
        return np.bincount(index, x, minlength=3*NBINS).astype('i8').reshape(3, NBINS)
    events = np.stack([count(None), count(fit['gain']), count(fit['harm'])], axis=2)
    assert events[..., 0].sum() == len(index)
    return dict(events=events.tolist(), cuts=CUTS, per_motion=n, fit_failures=failures)


def tune(model):
    dev, n, failures = examples('dev')
    x = dev['x']
    box = cells(x)
    net = dev['gain']-dev['harm']
    val = {}
    scans = []
    for name in ['Gap', 'Pair', 'Shield']:
        best = None
        for tau, delta, penalty in product(TAU, DELTA if name == 'Pair' else [0],
                                           PENALTY if name == 'Shield' else [0]):
            active = region(x, tau, delta)
            if penalty:
                active &= allow(model, penalty)[box, :2].all(1)
            count = int(active.sum())
            f, r, s = [int(net[active & (dev['law'] == k)].sum()) for k in range(3)]
            valid = min(r, s)*1024 >= -20*n
            key = (f+min(r, s), 2*f+r+s, -count, tau, penalty+delta)
            item = dict(method=name, tau=tau, delta=delta, penalty=penalty, advances=count,
                        gain20_F=f, gain20_R=r, gain20_S=s, worst20=key[0],
                        sum20=key[1], admissible=int(valid))
            scans.append(item)
            if valid and (best is None or key > best):
                val[name] = item
                best = key
        assert best is not None and best[0] >= 0
    for r in scans:
        r['selected'] = int(r is val[r['method']])
    assert len(scans) == 100
    model.update(selected=val, dev_per_motion=n, dev_failures=failures)
    return scans


def fit():
    setup()
    params = train()
    rows = tune(params)
    with patch.object(groups, 'HERE', HERE):
        groups.table('scan.csv', rows)
    files = [p for *_, p in sets()]+[HERE/'scan.csv']
    files += [REPO/('b4519e_'+k+'.py') for k in ('motion', 'source', 'meter', 'bank', 'policy', 'fit')]
    params.update(plan=PLAN, prior=PRIOR, order=list(FIT),
                  files={p.relative_to(REPO).as_posix():digest(p) for p in files})
    dump(HERE/'timing.json', params)
    print('RISK_MODEL', digest(HERE/'timing.json'), params['selected'])
    print('TRAIN_DEV_GUARD', params['fit_failures'], params['dev_failures'])


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    fit()
