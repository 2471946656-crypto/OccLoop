"""Fit two conditional forecasts on new T/R/J groups. No testing in this module."""
import json
import numpy as np
from b4514_packets import references
from b4515_grid import save, npz, digest
from b4515d_bank import ROOT, checked, spec, N, CHUNK, SPLITS, shard, verify_bank
from b4515d_policy import FEATURES, HEADS, columns, inputs, features, ends, sigmoid

RIDGE = .01


def attach(part, name, d, grid):
    """Only for supervision or scoring. Never expose these arrays to prediction."""
    case = spec(grid, part, name)
    raw = []
    for j in range(N[part]//CHUNK):
        with np.load(shard(part, name, j)) as f:
            raw.append({k: f[k] for k in ('seed', 'slot', 'keep', 'actual', 'rotation', 'target', 'envelope')})
    fields = {k: np.concatenate([row[k] for row in raw]) for k in raw[0]}
    for k in ('seed', 'slot', 'keep'):
        np.testing.assert_array_equal(case[k], fields[k])
    n, m, w = d['address'].shape
    def expand(key):
        a = fields[key]
        return np.repeat(a[:, None], m, axis=1).reshape(-1, *a.shape[2:])
    v = dict(center=d['center'].reshape(-1, 9, 2, 2),
             envelope=np.repeat(fields['envelope'], m*w, 0),
             actual=expand('actual'), rotation=expand('rotation'))
    ref = {k: a.reshape(n, m, w, *a.shape[1:]) for k, a in references(v).items()}
    i, _, h = np.indices(d['address'].shape)
    q = d['address']
    reply = (case['patterns'][None, :, None] >> q & 1).astype('i1')
    physical = np.sign(fields['target'][i, h, q+5]).astype('i1')
    if w == 2:
        assert np.all(ref['truth'] + ref['truth'][:, ::-1, ::-1] == 1)
        assert np.all(reply + reply[:, ::-1, ::-1] == 1)
    return dict(seed=case['seed'], keep=case['keep'], physical=physical, reply=reply, **ref)


def mass(patterns, worlds):
    k = np.array([int(m).bit_count() for m in patterns])
    weight = np.array([12, 3, 2, 0, 0] if worlds == 2 else [36, 9])[k]
    assert worlds in (1, 2) and weight.sum()*worlds == 72
    return weight


def supervision(d, y, patterns):
    """Integrate the response channel, preserving the paired supervision."""
    b, a, responsive = ends(d['potential'])
    moved = a != b[..., None]
    honest = np.take_along_axis(moved, y['reply'][..., None], -1)[..., 0]
    p = np.where(responsive, np.where(honest, .95, .05), 0.)
    wrong = b != y['truth']
    x, enabled, _ = features(inputs(d))
    assert np.array_equal(enabled, responsive) and not y['bad_input'].any()
    weights = mass(patterns, b.shape[2])
    weights = np.broadcast_to(weights[None, :, None], b.shape)
    ix = responsive & (weights > 0)
    return x[ix], p[ix], wrong[ix].astype(float), weights[ix].astype(float)


def logistic(z, y, weight):
    """Weighted ridge logistic regression, unpenalized intercept, Newton steps."""
    x = np.column_stack([np.ones(len(z)), z])
    w = weight/weight.sum()
    beta = np.zeros(x.shape[1])
    regular = np.r_[0., np.full(z.shape[1], RIDGE)]

    def value(b):
        t = x @ b
        return w @ (np.logaddexp(0., t)-y*t) + .5*regular @ (b*b)

    def gradient(b):
        p = sigmoid(x @ b)
        return p, x.T @ (w*(p-y)) + regular*b

    for step in range(80):
        p, g = gradient(beta)
        if np.max(abs(g)) < 1e-10:
            break
        h = x.T @ ((w*p*(1-p))[:, None]*x) + np.diag(regular)
        move = np.linalg.solve(h, g)
        rate = 1.
        while value(beta-rate*move) > value(beta)-1e-4*rate*(g @ move)+1e-15:
            rate *= .5
            if rate < 1e-12:
                raise ArithmeticError('No descent')
        beta -= rate*move
    norm = float(np.max(abs(gradient(beta)[1])))
    if not norm < 1e-8:
        raise ArithmeticError('Unconverged fit')
    return dict(coef=beta.tolist(), gradient=norm, loss=float(value(beta)), iterations=step)


def estimate(samples):
    x, p, c, w = [np.concatenate(v) for v in zip(*samples)]
    u = w / w.sum()
    constant = u @ np.column_stack([p*c, p*(1-c), 1-p])
    fits = {}
    for head in HEADS:
        a = x[:, columns(head)]
        center = u @ a
        scale = np.sqrt(u @ (a-center)**2)
        scale = np.where(scale > 1e-8, scale, 1.)
        z = (a-center)/scale
        fits[head] = dict(mean=center.tolist(), scale=scale.tolist(),
                          switch=logistic(z, p, w), correct=logistic(z, c, p*w))
    return dict(features=FEATURES, ridge=RIDGE, q=.05, responsive_rows=len(p),
                constant=constant.tolist(), fits=fits)


def read_model():
    model = json.loads((ROOT/'model.json').read_bytes())
    assert model['fit_manifest'] == digest(ROOT/'fit'/'bound.json')
    assert model['ridge'] == RIDGE and model['features'] == FEATURES
    for key, value in model['fit_labels'].items():
        assert digest(ROOT/'fit'/key) == value
    return model


def main():
    out = ROOT/'model.json'
    if not __debug__ or out.exists() or (ROOT/'test').exists():
        raise RuntimeError('Fit once before any test rendering with assertions enabled')
    grid = checked()
    manifest = verify_bank('fit')
    samples = []
    hashes = {}
    for name in SPLITS['fit']:
        with np.load(ROOT/'fit'/f'{name}_potential.npz') as f:
            d = dict(f)
        y = attach('fit', name, d, grid)
        assert y['keep'].all()
        samples.append(supervision(d, y, grid[f'fit_{name}_patterns']))
        key = ROOT/'fit'/f'{name}_labels.npz'
        npz(key, **y)
        hashes[key.name] = digest(key)
    m = estimate(samples)
    save(out, dict(**m, fit_manifest=manifest, fit_labels=hashes))
    print('Responsive fit rows', m['responsive_rows'], 'hash', digest(out))


if __name__ == '__main__':
    main()
