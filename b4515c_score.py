"""Label attachment, release checks and the ten prespecified paired contrasts."""
import json
import numpy as np
from b4514_packets import references
from b4514_score import exact
from b4515_score import safety
from b4515_grid import FROZEN, LAWS, N, SHARD, digest, npz, save
from b4515c_policy import TARGET, METHODS, ROUTES
from b4515c_grid import ROOT, raw_path, checked

RATES = [0, 1, 5, 10, 25, 50]
TESTS = {'J_01': ['peak', 'local', 'split_net', 'guard_dp'],
         'TQ_2': ['direct', 'anchor', 'root_anchor', 'root_split', 'dp32', 'dp28']}
CHECKS = ['TQ_0', 'TQ_1', 'TQ_2', 'R_01', 'J_01', 'L_0', 'L_1']


def attach(d, grid, law):
    """The first point where labels and the common execution record are used."""
    patterns = grid[law + '_patterns']
    m = len(patterns)
    raw = []
    for j in range(N // SHARD):
        with np.load(raw_path(law, j)) as f:
            raw.append({k: f[k] for k in ('seed', 'keep', 'slot', 'actual', 'rotation',
                                          'envelope', 'target')})
    bank = {k: np.concatenate([v[k] for v in raw]) for k in raw[0]}
    for k in ('seed', 'keep', 'slot'):
        np.testing.assert_array_equal(bank[k], grid[law + '_' + k])
    n, _, w = d['mask'].shape
    v = dict(center=d['center'].reshape(-1, 9, 2, 2),
             envelope=np.repeat(bank['envelope'], m*w, 0))
    for k in ('actual', 'rotation'):
        a = bank[k]
        v[k] = np.repeat(a[:, None], m, axis=1).reshape(-1, *a.shape[2:])
    ref = {k: z.reshape(n, m, w, *z.shape[1:]) for k, z in references(v).items()}
    address = d['address']
    assert address.shape == (n, m, w) and np.isin(address, range(4)).all()
    reply = ((patterns[None, :, None] >> address) & 1).astype('i1')
    i, _, h = np.indices(address.shape)
    physical = np.sign(bank['target'][i, h, address+5]).astype('i1')
    pred = d['potential']
    selected = np.where(reply[..., None, None] == 0, pred, pred[..., ::-1])
    if w == 2:
        assert np.all(reply + reply[:, ::-1, ::-1] == 1)
        assert np.all(ref['truth'] + ref['truth'][:, ::-1, ::-1] == 1)
        np.testing.assert_array_equal(selected, selected[:, ::-1, ::-1, :, ::-1])
    return dict(seed=bank['seed'], keep=bank['keep'], physical=physical,
                reply=reply, decisions=selected, **ref)


def outcomes(e):
    z = e.reshape(-1, len(METHODS), 2)
    n = len(z)
    methods = {}
    for j, name in enumerate(METHODS):
        a, b = z[:, j].T
        h, i = int(a.sum()), int(b.sum())
        methods[name] = dict(honest=h, inverted=i, changed=int((a != b).sum()),
                             units20=19*h+i, percent=[((100-q)*h + q*i)/n for q in RATES])
    return dict(n=n, methods=methods)


def mechanism(d, y, use):
    """Here 'decisive' means that changing the one status reply changes identity."""
    a = d['reading'][use][..., 5:, -1]
    q = d['address'][use]
    signs = d['signs'][use]
    truth = y['truth'][use]
    active = np.ptp(np.sign(a), axis=-1) > 0
    split = np.prod(signs, axis=-1) == -1
    measured = np.take_along_axis(np.sign(a), q[..., None], axis=-1)[..., 0]
    corrected = measured * (1 - 2*y['reply'][use])
    physical = y['physical'][use]
    matches = corrected == physical
    sign_true_exit = np.take_along_axis(signs, truth.clip(min=0)[..., None], axis=-1)[..., 0]
    choice = y['decisions'][use]
    s = choice[..., 0, :]
    wrong = s[..., 0] != truth
    move = s[..., 0] != s[..., 1]
    override = s[..., 0] != choice[..., METHODS.index('guard_dp'), 0]
    peak_error = choice[..., METHODS.index('peak'), 0] != truth
    assert not (override & ~(active & split)).any()
    assert not (move & ~active).any()
    data = {}
    for tag, group in [('all', np.ones_like(active)), ('inactive', ~active),
                       ('active_split', active & split), ('active_other', active & ~split)]:
        def number(v):
            return int((v & group).sum())
        data[tag] = dict(n=int(group.sum()), separated=number(split), decisive=number(move),
                         override=number(override), zero=number((corrected == 0) | (physical == 0)),
                         honest_wrong=number(wrong), wrong_sign_correct=number(wrong & matches),
                         right_sign_correct=number(~wrong & matches),
                         separated_true_opposite=number(split & (sign_true_exit != physical)),
                         peak_honest_wrong=number(peak_error),
                         peak_fixed=number(peak_error & ~wrong), peak_harmed=number(~peak_error & wrong))
    return data


def evaluate(d, y, patterns):
    e = (y['decisions'] != y['truth'][..., None, None]) | (y['truth'][..., None, None] < 0)
    k = np.array([int(code).bit_count() for code in patterns])
    table = {}
    for name, select in [('all', np.ones(len(e), bool)), ('release', y['keep'])]:
        data = dict(**{key: y[key][select] for key in ('truth', 'true_paths', 'bad_input', 'max_error')},
                    **{key: d[key][select] for key in ('cuts', 'available', 'mask')})
        data['answers'] = y['decisions'][select].reshape(*data['truth'].shape, -1)
        rows = {}
        for value in np.unique(k):
            mask = select[:, None] & (k == value)[None, :]
            rows[str(value)] = dict(**outcomes(e[mask]), mechanism=mechanism(d, y, mask),
                                    addresses=np.bincount(d['address'][mask].ravel(), minlength=4).tolist())
        table[name] = dict(safety=safety(data), flips=rows)
    return table, e, k


def units(a):
    return int((a.sum(axis=tuple(range(a.ndim-1))) @ [19, 1]))


def compare(z, name):
    """One row per group, all its masks and worlds stay paired."""
    a = z[..., 0, :]
    b = z[..., METHODS.index(name), :]
    d = (b.astype('i8') - a).sum(axis=1) @ [19, 1]
    n = a[..., 0].size
    delta = units(b) - units(a)
    assert d.sum() == delta == units(b & ~a) - units(~b & a)
    return dict(n=n, target20=units(a), baseline20=units(b), corrected20=units(b & ~a),
                added20=units(~b & a), gain_points=5*delta/n,
                within_limit=delta*50 >= -n), d


def paired(pieces, name, seed):
    result, d = compare(np.concatenate(pieces), name)
    # Common integer rescaling leaves the randomization tail unchanged.
    factor = max(int(np.gcd.reduce(abs(d))), 1)
    test = exact(d//factor)
    rng = np.random.default_rng([451531, seed])
    bootstrap = np.zeros(20000, dtype='i8')
    start = 0
    for item in pieces:
        seq = d[start:start+len(item)]
        value, counts = np.unique(seq, return_counts=True)
        bootstrap += rng.multinomial(len(item), counts/len(item), size=len(bootstrap)) @ value
        start += len(item)
    assert start == len(d)
    return dict(**result, groups=len(d), better=int((d > 0).sum()), worse=int((d < 0).sum()),
                ci_points=np.percentile(bootstrap*5/result['n'], [2.5, 97.5]).tolist(),
                tail=test['tail'], nonzero=test['nonzero_groups'], p=test['p'],
                passed=bool(d.sum() > 0 and 200*int(test['tail']) < 1 << test['nonzero_groups']))


def summarize(errors):
    def pool(key):
        laws, counts = key.split('_')
        pieces = []
        for law in laws:
            e, k = errors[law]
            select = np.isin(k, list(map(int, counts)))
            pieces.append(e[:, select].reshape(len(e), -1, len(METHODS), 2))
        return pieces
    endpoints, comparisons, checks = {}, {}, {}
    seed = 0
    for key, names in TESTS.items():
        data = pool(key)
        all_rows = np.concatenate(data)
        if key == 'TQ_2':
            assert (all_rows.sum((1, 3)) == all_rows.shape[1]).all()
        endpoints[key] = outcomes(all_rows)
        for method in names:
            comparisons[key + '/' + method] = paired(data, method, seed)
            seed += 1
    for key in CHECKS:
        for method in (['peak'] if key == 'TQ_2' else ['peak', 'ignore']):
            checks[key + '/' + method] = compare(np.concatenate(pool(key)), method)[0]
    return dict(endpoints=endpoints, comparisons=comparisons, checks=checks,
                all_ten=all(m['passed'] for m in comparisons.values()),
                guardrails=all(m['within_limit'] for m in checks.values()))


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    grid = checked()
    manifest = ROOT / 'bound.json'
    lock = json.loads(manifest.read_bytes())
    assert lock['source'] == FROZEN and lock['methods'] == METHODS and lock['routes'] == ROUTES
    assert METHODS[0] == TARGET and len(lock['sha256']) == 46
    for key, value in lock['sha256'].items():
        assert digest(ROOT / key) == value
    scores, hashes, release, full = {}, {}, {}, {}
    for law in LAWS:
        with np.load(ROOT / (law + '_potential.npz')) as f:
            d = dict(f)
        y = attach(d, grid, law)
        name = ROOT / (law + '_labels.npz')
        npz(name, **y)
        hashes[name.name] = digest(name)
        assert (y['keep'].reshape(-1, 20).sum(1) == 18).all()
        score, e, k = evaluate(d, y, grid[law + '_patterns'])
        scores[law] = score
        full[law], release[law] = (e, k), (e[y['keep']], k)
        print(law, score['release']['safety']['passed'], flush=True)
        del d, y
    primary = summarize(release)
    unfiltered = {'J_01': outcomes(full['J'][0]),
                  'TQ_2': outcomes(np.concatenate([full[k][0][:, full[k][1] == 2] for k in 'TQ']))}
    record = dict(target=TARGET, methods=METHODS, q_percent=RATES, bound=digest(manifest),
                  labels=hashes, scores=scores, unfiltered=unfiltered,
                  safety=all(x['release']['safety']['passed'] for x in scores.values()), **primary)
    save(ROOT / 'results.json', record)
    print('All ten, guardrails, safety:', record['all_ten'], record['guardrails'], record['safety'])


if __name__ == '__main__':
    main()
