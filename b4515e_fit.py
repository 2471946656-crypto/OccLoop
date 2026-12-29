"""Fit B45.15e on the already published B45.15d development groups only."""
from pathlib import Path
import json
import numpy as np
from b4515_grid import save, digest
from b4515d_bank import ROOT as PRIOR, verify_bank
from b4515d_fit import mass, read_model, logistic, RIDGE
from b4515d_policy import inputs, features, ends, FEATURES
from b4515e_policy import Q

ROOT = Path('b45/value')
ORIGINAL = '5c5cf8b7b8a431f49882c648a9e23e5b4a12c9261fd4c82838870c708ebc0362'
FIT_BANK = 'b782f1728048d629fa981dff97dbd42d7a70f95a9c3632a716d0f855ec6ee65d'


def previous():
    assert digest(PRIOR/'model.json') == ORIGINAL
    old = read_model()
    assert old['fit_manifest'] == FIT_BANK
    return old


def read_pair():
    m = json.loads((ROOT/'model.json').read_bytes())
    assert m['prior'] == ORIGINAL and m['fit_manifest'] == FIT_BANK
    assert m['features'] == FEATURES and m['q'] == Q and m['ridge'] == RIDGE
    return m


def samples(d, y, codes):
    b, _, _ = ends(d['potential'])
    x = features(inputs(d))[0]
    w = np.broadcast_to(mass(codes, b.shape[-1])[None, :, None], b.shape)
    good = (d['mask'] == 3) & (w > 0)
    assert y['keep'].all() and not y['bad_input'].any() and np.isin(y['truth'], (0, 1)).all()
    # Supervise physical, pre-noise status. Apply report reliability only at inference.
    truth = y['truth'][good]
    same = b[good] == truth
    follow = (b[good] ^ y['reply'][good]) == truth
    return x[good], same.astype(float), follow.astype(float), w[good].astype(float)


def fit(inputs_by_law):
    x, a, b, w = [np.concatenate(field) for field in zip(*inputs_by_law)]
    u = w/w.sum()
    def heads(t):
        mean = u @ t
        sd = np.sqrt(u @ ((t-mean)**2))
        scale = np.where(sd > 1e-8, sd, 1.)
        z = (t-mean)/scale
        return dict(mean=mean.tolist(), scale=scale.tolist(), fixed=logistic(z, a, w),
                    follow=logistic(z, b, w))
    return dict(prior=ORIGINAL, fit_manifest=FIT_BANK, features=FEATURES, q=Q, ridge=RIDGE,
                included=[len(s[0]) for s in inputs_by_law], full=heads(x), static=heads(x[:, :19]))


def main():
    if not __debug__ or (ROOT/'model.json').exists() or (ROOT/'bank').exists():
        raise RuntimeError('Fit once, before acquisition, with assertions enabled')
    previous()
    assert verify_bank('fit') == FIT_BANK
    examples = []
    with np.load(PRIOR/'design.npz') as grid:
        for law in 'TRJ':
            folder = PRIOR/'fit'
            with np.load(folder/f'{law}_potential.npz') as d, np.load(folder/f'{law}_labels.npz') as y:
                np.testing.assert_array_equal(y['seed'], grid[f'fit_{law}_seed'])
                assert len(y['seed']) == 320
                examples.append(samples(dict(d), dict(y), grid[f'fit_{law}_patterns']))
    model = fit(examples)
    save(ROOT/'model.json', model)
    print('Ambiguous development packets T R J', model['included'], digest(ROOT/'model.json'))
    print('Maximum gradient', max(model[k][h]['gradient'] for k in ['full','static'] for h in ['fixed','follow']))


if __name__ == '__main__':
    main()
