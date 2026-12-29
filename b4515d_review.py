"""Read-only NumPy audit of the B45.15d published files. No inference imports."""
from decimal import Decimal, localcontext
from pathlib import Path
from hashlib import sha256
from math import comb
import json
import numpy as np

ROOT = Path(__file__).resolve().parent / 'b45' / 'gain'
SOURCE = '9c2ced95de5fa7fd27a41b6c5c88fd2909a6cc47b4aa162b509ab088aa07dbb7'
OLD = ['split', 'peak', 'local', 'split_net', 'guard_dp', 'direct', 'anchor', 'ignore',
       'profile', 'root_split', 'median_split', 'root_peak', 'root_anchor', 'dp32', 'dp28']
FIT = ['gate', 'static', 'branches']
SELECT = FIT + ['responsive', 'mixed']
METHODS = SELECT + OLD
COMPARE = ['ignore', 'anchor', 'guard_dp', 'profile', 'peak', 'root_anchor',
           'dp32', 'dp28', 'static', 'branches', 'responsive', 'mixed']


def check(path, h):
    assert sha256(path.read_bytes()).hexdigest() == h, path


def tables(part, label_hashes, manifest_hash):
    manifest = ROOT / part / 'bound.json'
    check(manifest, manifest_hash)
    files = json.loads(manifest.read_bytes())['sha256']
    assert len(files) == (16 if part == 'fit' else 47)
    for key, h in files.items():
        check(ROOT / key, h)
    for key, h in label_hashes.items():
        check(ROOT / part / key, h)
    return len(files)+len(label_hashes)


def cases(part, name, design):
    root = ROOT / part
    prefix = part + '_' + name + '_'
    with np.load(root/f'{name}_potential.npz') as f, np.load(root/f'{name}_labels.npz') as y:
        d = {**dict(f), **dict(y)}
    for k in ('seed', 'keep'):
        np.testing.assert_array_equal(d[k], design[prefix+k])
    assert (d['keep'].reshape(-1, 20).sum(1) == (20 if part == 'fit' else 18)).all()
    m = design[prefix+'patterns']
    size = tuple(d['address'].shape)
    assert len(size) == 3 and size[1:] == ((16, 2) if name in 'TQ' else (5, 1))
    assert np.isin(d['potential'], [0, 1]).all() and np.isin(d['truth'], [0, 1]).all()
    np.testing.assert_array_equal(d['potential'][..., :13, :], d['routes'] % 2)
    np.testing.assert_array_equal(d['address'], np.argmax(abs(d['reading'][..., 5:, 8]), axis=-1))
    raw = np.array([[(int(v) >> j) & 1 for j in range(4)] for v in m])
    bit = raw[np.arange(len(m))[None, :, None], d['address']]
    np.testing.assert_array_equal(bit, d['reply'])
    k = raw.sum(1)
    count = np.bincount(k)
    w = np.array([72//((3 if size[2] == 2 else 2)*count[t]*size[2]) if t <= 2 else 0 for t in k])
    assert int(w.sum())*size[2] == 72
    mask = (d['cuts'] % 4) == 0
    correct = (np.arange(24) % 2) == d['truth'][..., None]
    assert not (d['true_paths'] & ~mask).any()
    assert (mask & correct).any(-1).all() and d['true_paths'].any(-1).all()
    assert d['available'].all() and not d['bad_input'].any()
    bits = mask[..., ::2].any(-1).astype(int) + 2*mask[..., 1::2].any(-1)
    np.testing.assert_array_equal(bits, d['mask'])
    if size[2] == 2:
        assert (bit + bit[:, ::-1, ::-1] == 1).all()
        assert (d['truth'] + d['truth'][:, ::-1, ::-1] == 1).all()
        for key in ['potential', 'address', 'signs'] + (['gated', 'forecast', 'admit'] if part == 'test' else []):
            np.testing.assert_array_equal(d[key], d[key][:, ::-1, ::-1])
    return d, k, np.broadcast_to(w[None, :, None], size)


def rebuild(d):
    """Independent feature calculation from stored sensor and route tables."""
    cand = d['potential'].reshape(-1, len(OLD), 2)
    b = cand[:, OLD.index('ignore'), 0]
    anchor = cand[:, OLD.index('anchor')]
    use = anchor.min(1) != anchor.max(1)
    m = d['reading'].reshape(-1, 9, 9)[:, -4:]
    v = m[:, :, 8]
    sign = np.sign(v)
    xy = d['center'].reshape(-1, 9, 2, 2)
    axis = xy[:, -5:, 1]-xy[:, -5:, 0]
    phi = np.arctan2(axis[:, :, 1], axis[:, :, 0])
    counts = (d['cuts'].reshape(-1, 12, 2) % 4 == 0).sum(1)
    s = d['signs'].reshape(-1, 2).astype(int)
    i = np.arange(len(b))
    blocks = [abs(v), np.sqrt(np.var(m[:, :, :8], axis=-1)), abs(np.cos(np.diff(phi))),
              sign[:, 1:]*sign[:, :-1], counts[i, b], counts[i, 1-b],
              abs(s[:, 0]-s[:, 1]) == 2, cand[:, OLD.index('profile'), 0] != b]
    for control in ['anchor', 'direct', 'guard_dp', 'root_anchor', 'peak', 'split', 'dp32', 'dp28']:
        blocks.append(cand[:, OLD.index(control)] ^ b[:, None])
    return np.column_stack(blocks), use, sign.min(1) != sign.max(1), b, anchor


def subset(k, X):
    return X if k == 'gate' else X[:, :19] if k == 'static' else X[:, 19:]


def head(x, params):
    b = np.array(params['coef'])
    return 1 / (1 + np.exp(-np.clip(x @ b[1:]+b[0], -700, 700)))


def training(model, design):
    parts = []
    for law in 'TRJ':
        d, _, w = cases('fit', law, design)
        x, use, _, b, anchor = rebuild(d)
        indexed = d['reply'].ravel()
        switch = np.zeros(len(b))
        for bit in (0, 1):
            chance = np.where(indexed == bit, .95, .05)
            switch += chance*(anchor[:, bit] != b)
        ok = use & (w.ravel() > 0)
        y = d['truth'].ravel() != b
        parts.append((x[ok], y[ok], switch[ok], w.ravel()[ok]))
    x, y, change, weight = [np.concatenate(v) for v in zip(*parts)]
    assert len(x) == model['responsive_rows'] and x.shape[1] == 35 and model['ridge'] == .01
    prior = np.average(np.column_stack([change*y, change*~y, 1-change]), weights=weight, axis=0)
    np.testing.assert_allclose(prior, model['constant'], rtol=0, atol=2e-12)
    bound = 0.
    for key in FIT:
        spec = model['fits'][key]
        v = subset(key, x)
        mu = np.average(v, axis=0, weights=weight)
        sd = np.sqrt(np.average((v-mu)**2, axis=0, weights=weight))
        sd[sd <= 1e-8] = 1.
        np.testing.assert_allclose(mu, spec['mean'], rtol=0, atol=2e-12)
        np.testing.assert_allclose(sd, spec['scale'], rtol=0, atol=2e-12)
        z = (v-mu)/sd
        for name, target, w in [('switch', change, weight), ('correct', y, weight*change)]:
            beta = np.array(spec[name]['coef'])
            t = head(z, spec[name]) - target
            g = np.r_[np.average(t, weights=w), np.average(t[:, None]*z, axis=0, weights=w)]
            g[1:] += .01*beta[1:]
            bound = max(bound, float(np.max(abs(g))))
    assert bound < 1e-8
    return bound


def forecast(d, model):
    x, use, mixed, b, anchor = rebuild(d)
    flags, prob = [], []
    for key in FIT:
        spec = model['fits'][key]
        z = (subset(key, x)-spec['mean'])/spec['scale']
        switch = head(z, spec['switch'])
        fix = head(z, spec['correct'])
        flags.append(use & (fix > .5))
        prob.append(np.column_stack([switch*fix, switch-switch*fix, 1-switch]))
    prob.append(np.tile(model['constant'], (len(b), 1)))
    pred = np.stack(prob, axis=1)
    pred[~use] = [0., 0., 1.]
    allow = np.column_stack([*flags, use, mixed & use])
    selected = np.tile(b[:, None, None], (1, len(SELECT), 2))
    for j, yes in enumerate(allow.T):
        selected[yes, j] = anchor[yes]
    np.testing.assert_array_equal(d['gated'].reshape(selected.shape), selected)
    np.testing.assert_array_equal(d['admit'].reshape(allow.shape), allow)
    gap = float(abs(pred - d['forecast'].reshape(pred.shape)).max())
    assert gap < 1e-10
    both = np.concatenate([d['gated'], d['potential']], axis=-2)
    received = np.take_along_axis(both, np.arange(2) ^ d['reply'][..., None, None], -1)
    np.testing.assert_array_equal(received, d['decisions'])
    return gap, received != d['truth'][..., None, None]


def compare_stats(d, e, use, table):
    """Integer weights or a unit weight for a raw stratum."""
    z = e.reshape(-1, len(METHODS), 2)
    weight = use.ravel()
    n = int(weight.sum())
    assert table['mass'] == n
    for j, tag in enumerate(METHODS):
        v = table['methods'][tag]
        h, i = weight @ z[:, j].astype(int)
        assert (h, i, 19*h+i) == (v['honest'], v['inverted'], v['units20'])
        delta = z[:, OLD.index('ignore')+len(SELECT)].astype(int)-z[:, j].astype(int)
        assert weight @ ((delta > 0) @ [19, 1]) == v['corrected20']
        assert weight @ ((delta < 0) @ [19, 1]) == v['added20']
        for q, score in zip((0,1,5,10,25,50), v['percent'], strict=True):
            assert abs(((100-q)*h + q*i)/n-score) < 1e-10
    active = d['admit'].reshape(-1, len(SELECT))
    assert (weight @ active.astype(int)).tolist() == [table['admitted'][k] for k in SELECT]
    category = np.zeros((len(z), 3))
    loss = np.zeros((len(z), 4))
    pred = d['forecast'].reshape(-1, 4, 3)
    for j, chance in enumerate((.95, .05)):
        a = z[:, METHODS.index('ignore'), j]
        b = z[:, METHODS.index('responsive'), j]
        target = np.column_stack([a & ~b, b & ~a, a == b])
        category += chance*target
        loss += chance*((pred-target[:, None, :])**2).sum(-1)
    def avg(x):
        return np.average(x, axis=0, weights=weight)
    close = lambda x, y: np.testing.assert_allclose(x, y, rtol=0, atol=1e-11)
    close(avg(category), table['observed'])
    close(avg(active[:, :1]*category), table['selected'])
    close(avg(active[:, :1]*pred[:, 0]), table['predicted_selected'])
    probs = avg(pred)
    scores = avg(loss)
    for j, name in enumerate(FIT + ['constant']):
        close(probs[j], table['forecasts'][name]['forecast'])
        close(scores[j], table['forecasts'][name]['brier'])


def comparison(d, method, seed, saved):
    corrected = added = 0
    rng = np.random.default_rng([451544, seed])
    boot = np.zeros(20000, dtype=int)
    shifts = []
    for law in 'QL':
        _, error, weight = d[law]
        diff = error[..., METHODS.index(method), :].astype(int) - error[..., 0, :].astype(int)
        benefit = weight * (19*(diff[..., 0] > 0) + (diff[..., 1] > 0))
        harm = weight * (19*(diff[..., 0] < 0) + (diff[..., 1] < 0))
        corrected += int(benefit.sum())
        added += int(harm.sum())
        group = (benefit-harm).sum((1, 2))
        assert group.size == 576
        values, freq = np.unique(group, return_counts=True)
        draws = rng.multinomial(576, freq/576, size=len(boot))
        boot += (draws*values).sum(1)
        shifts.extend(group.tolist())
    assert (corrected, added) == (saved['corrected20'], saved['added20'])
    assert abs(5*sum(shifts)/(1152*72)-saved['gain_points']) < 1e-10
    wins = sum(t > 0 for t in shifts)
    losses = sum(t < 0 for t in shifts)
    n = wins + losses
    assert (wins, losses, len(shifts)-n) == (saved['wins'], saved['losses'], saved['ties'])
    num = sum(comb(n, j) for j in range(n+1) if abs(2*j-n) >= abs(wins-losses))
    assert str(num) == saved['tail']
    with localcontext() as ctx:
        ctx.prec = 18
        assert str(Decimal(num)/Decimal(2**n)) == saved['p']
    ci = np.quantile(5*boot/(1152*72), [.025, .975])
    np.testing.assert_allclose(ci, saved['ci_points'], rtol=0, atol=1e-12)
    assert bool(240*num < 2**n and wins > losses and corrected > added and ci[0] > 0) == saved['passed']


def join(cache, names, stats):
    data = {key: np.concatenate([cache[law][0][key].reshape(-1, *cache[law][0][key].shape[3:])
                                for law in names]) for key in ('admit', 'forecast')}
    errors = np.concatenate([cache[k][1].reshape(-1, len(METHODS), 2) for k in names])
    weights = np.concatenate([cache[k][2].ravel() for k in names])
    compare_stats(data, errors, weights, stats)


def inspect_result(score, model, grid):
    full, held = {}, {}
    largest = 0.
    totals = np.zeros(4, dtype=int)
    for law in 'TQRJL':
        d, k, w = cases('test', law, grid)
        gap, error = forecast(d, model)
        largest = max(gap, largest)
        for tag, take in [('all', np.ones(len(error), bool)), ('release', d['keep'])]:
            table = score['scores'][law][tag]
            counts = table['safety']
            m = d['mask'][take]
            v = [m.size, int((m != 3).sum()), int((m == 3).sum()), int(d['true_paths'][take].sum())]
            assert v == [counts[f] for f in ('n', 'correct', 'ambiguous', 'references')]
            if tag == 'release':
                totals += v
            assert all(counts[t] == 0 for t in ('empty', 'wrong', 'removed','missing','excluded','invalid','lost_groups'))
            assert counts['passed'] and abs((1-counts['upper'])**len(m)-.01) < 1e-12
            for j in np.unique(k):
                chosen = np.broadcast_to(take[:, None, None] & (k == j)[None, :, None], w.shape)
                compare_stats(d, error, chosen.astype(int), table['flips'][str(j)])
                if j == 2:
                    assert (error[take][:, k == 2].sum((1, 2, 4)) == 12).all()
        sub = {key: d[key] for key in ('admit', 'forecast')}
        full[law] = sub, error, w
        hold = d['keep']
        held[law] = {key: v[hold] for key,v in sub.items()}, error[hold], w[hold]
        del d
    join(full, 'QL', score['unfiltered'])
    join(held, 'QL', score['primary'])
    join(held, 'TRJ', score['secondary'])
    for j, name in enumerate(COMPARE):
        comparison(held, name, j, score['contrasts'][name])
    assert len(score['checks']) == 7 and len(score['contrasts']) == 12
    for key, result in score['checks'].items():
        law, other = key.split('/')
        row = score['scores'][law[0]]['release']['flips'][law[-1]]
        m = row['methods']
        extra = m['gate']['units20']-m[other]['units20']
        assert (50*extra <= row['mass']) == result['passed']
        assert abs(5*extra/row['mass']-result['extra_points']) < 1e-12
    forecasts = score['primary']['forecasts']
    flags = dict(comparisons=all(k['passed'] for k in score['contrasts'].values()),
                 safeguards=all(k['passed'] for k in score['checks'].values()),
                 forecasts=forecasts['gate']['brier'] < min(forecasts[k]['brier'] for k in ('static','constant')),
                 safety=True)
    assert score['flags'] == flags and score['replace'] == all(flags.values())
    return largest, totals.tolist()


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    check(ROOT/'results.json', SOURCE)
    r = json.loads((ROOT/'results.json').read_bytes())
    check(ROOT/'model.json', r['model'])
    model = json.loads((ROOT/'model.json').read_bytes())
    count = tables('fit', model['fit_labels'], model['fit_manifest'])
    count += tables('test', r['labels'], r['bound'])
    assert r['methods'] == METHODS
    with np.load(ROOT/'design.npz') as f:
        grid = dict(f)
    ids = np.concatenate([v for k,v in grid.items() if k.endswith('_seed')])
    assert len(ids) == len(np.unique(ids)) == 4160
    gradient = training(model, grid)
    gap, totals = inspect_result(r, model, grid)
    print('Manifest entries', count, 'fit gradient', gradient, 'maximum probability gap', gap)
    print('Released decisions, unique, ambiguous, compatible paths:', *totals)
    print('Q/L expected errors in percent')
    for k in METHODS:
        print(k, round(r['primary']['methods'][k]['percent'][2], 6))
    print(r['flags'], 'Replace:', r['replace'])


if __name__ == '__main__':
    main()
