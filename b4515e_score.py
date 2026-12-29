"""Score B45.15e once on a bound bank. No fitting or policy inference here."""
import numpy as np
from b4514_packets import references
from b4515_grid import LAWS, N, SHARD, digest, npz, save
from b4515_score import safety
from b4515d_fit import mass
from b4515d_score import sign_test, RATES, CHECKS
from b4515e_bank import ROOT, checked, verify, shard
from b4515e_policy import METHODS, MAPS, CELLS

TESTS = ['ignore', 'direct', 'guard_dp', 'anchor', 'profile', 'peak', 'local', 'root_anchor',
         'dp32', 'dp28', 'gate', 'mixed', 'blind', 'limited', 'static_pair']
EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (0, 3)]
LABEL = ['D0', 'D1', 'A0', 'A1']


def attach(d, grid, law):
    patterns = grid[law+'_patterns']
    chunks = []
    for j in range(N//SHARD):
        with np.load(shard(law, j)) as f:
            chunks.append({k: f[k] for k in ('seed','keep','slot','actual','rotation','envelope','target')})
    raw = {k: np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    for k in ('seed','keep','slot'):
        np.testing.assert_array_equal(raw[k], grid[law+'_'+k])
    n, m, h = d['address'].shape
    data = dict(center=d['center'].reshape(-1, 9, 2, 2), envelope=np.repeat(raw['envelope'], m*h, 0))
    for k in ('actual','rotation'):
        a = raw[k]
        data[k] = np.repeat(a[:, None], m, axis=1).reshape(-1, *a.shape[2:])
    targets = {k: a.reshape(n, m, h, *a.shape[1:]) for k,a in references(data).items()}
    addr = d['address']
    assert np.isin(addr, np.arange(4)).all()
    reply = (patterns[None, :, None] >> addr & 1).astype('i1')
    r, _, w = np.indices(addr.shape)
    physical = np.sign(raw['target'][r, w, addr+5]).astype('i1')
    table = d['table']
    pred = np.where(reply[..., None, None] == 0, table, table[..., ::-1])
    if h == 2:
        assert np.all(reply + reply[:, ::-1, ::-1] == 1)
        assert np.all(targets['truth'] + targets['truth'][:, ::-1, ::-1] == 1)
        np.testing.assert_array_equal(pred, pred[:, ::-1, ::-1, :, ::-1])
    return dict(seed=raw['seed'], keep=raw['keep'], physical=physical, reply=reply, decisions=pred, **targets)


def check_safety(d, y, take):
    inputs = {k: d[k][take] for k in ('mask', 'cuts', 'available')}
    inputs.update({k: y[k][take] for k in ('truth','true_paths','bad_input','max_error')})
    choices = y['decisions'][take].reshape(*inputs['truth'].shape, -1)
    inputs['answers'] = choices
    record = safety(inputs)
    valid = (choices >= 0) & (choices <= 1)
    outside = (inputs['mask'][..., None] & (1 << choices.clip(0,1))) == 0
    record['outside'] = int((outside | ~valid).sum())
    record['passed'] = bool(record['passed'] and not record['outside'])
    return record


def effect(old, new, w):
    """Raw paired transitions separately for truthful and inverted replies."""
    fix = w @ (old & ~new)
    harm = w @ (~old & new)
    net = fix-harm
    return dict(fix=fix.tolist(), harm=harm.tolist(), units20=int(net @ [19, 1]))


def factorial(e, w, methods):
    a = [e[:, METHODS.index(m)] for m in methods]
    wrong = np.array([w @ v for v in a])
    assert (wrong[[0, 2], 0] == wrong[[0, 2], 1]).all()
    delta = {LABEL[i]+'_'+LABEL[j]: effect(a[i], a[j], w) for i,j in EDGES}
    v = {k: x['units20'] for k, x in delta.items()}
    assert v['D0_A1'] == v['D0_D1']+v['D1_A1'] == v['D0_A0']+v['A0_A1']
    interaction = v['A0_A1']-v['D0_D1']
    # Relative to an independent fair bit, the saving is .45*(inverted-honest).
    sham = 9*(wrong[:, 1]-wrong[:, 0])
    return dict(edges=delta, interaction20=interaction, honest=wrong[:, 0].tolist(),
                sham_minus_real20=dict(D1=int(sham[1]), A1=int(sham[3])))


def summarize(e, pick, pred, w):
    n = int(w.sum())
    before, chosen = e[:, METHODS.index('blind')], e[:, 0]
    use = pick >= 2
    assert np.all(chosen[~use] == before[~use])
    assert np.all(chosen[use].sum(-1) == 1) and np.all(before[:, 0] == before[:, 1])
    assert (pred >= 0.).all() and (pred[~use] == 0.).all()
    expected = float(w @ pred)
    value = effect(before, chosen, w)
    tally = {k: int(w @ (pick == j)) for j,k in enumerate(MAPS)}
    assert sum(tally.values()) == n
    stats = {}
    for j,k in enumerate(METHODS):
        h, i = map(int, w @ e[:, j])
        stats[k] = dict(honest=h, inverted=i, units20=19*h+i,
                        percent=[((100-q)*h+q*i)/n for q in RATES])
    assert stats['blind']['units20']-stats['pair']['units20'] == value['units20']
    return dict(mass=n, methods=stats, maps=tally, bit_mass=int(w @ use), predicted_gain=expected,
                realized_gain=value, factors={k: factorial(e, w, cell) for k,cell in CELLS.items()})


def observations(d, y, patterns):
    mistake = y['decisions'] != y['truth'][..., None, None]
    n, m, h = y['truth'].shape
    weights = np.broadcast_to(mass(patterns, h)[None, :, None], (n, m, h)).copy()
    assert (weights.sum((1, 2)) == 72).all()
    return dict(e=mistake, pick=d['choice'][..., 0], pred=d['gain'], w=weights)


def flattened(rows, weights=None):
    settings = dict(rows, w=weights) if weights is not None else rows
    return {k: v.reshape(-1, *v.shape[3:]) for k,v in settings.items()}


def one_law(d, y, patterns, obs):
    k = np.array([int(v).bit_count() for v in patterns])
    blocks = {}
    for name, take in [('all', np.ones(len(y['keep']), bool)), ('release', y['keep'])]:
        sub = {key: value[take] for key, value in obs.items()}
        strata = {}
        for j in np.unique(k):
            weights = np.broadcast_to((k == j).astype('i8')[None, :, None], sub['w'].shape)
            strata[str(j)] = summarize(**flattened(sub, weights))
            if j == 2:
                assert (sub['e'][:, k == 2].sum((1,2,4)) == 12).all()
        blocks[name] = dict(groups=int(take.sum()), safety=check_safety(d, y, take), flips=strata)
    return blocks


def pooled(cache, names):
    items = [flattened(cache[name]) for name in names]
    score = summarize(**{k: np.concatenate([v[k] for v in items]) for k in items[0]})
    return dict(groups=sum(len(cache[k]['w']) for k in names), **score)


def test(cache, method, j):
    total = []
    rng = np.random.default_rng([451554, j])
    samples = np.zeros(20000, dtype='i8')
    corrections = harms = 0
    for name in 'QL':
        row = cache[name]
        old = row['e'][..., METHODS.index(method), :]
        new = row['e'][..., 0, :]
        fix = (row['w']*((old & ~new) @ [19, 1])).sum((1, 2))
        harm = (row['w']*((new & ~old) @ [19, 1])).sum((1, 2))
        corrections += int(fix.sum())
        harms += int(harm.sum())
        diff = fix-harm
        total.append(diff)
        values, counts = np.unique(diff, return_counts=True)
        samples += rng.multinomial(len(diff), counts/len(diff), size=len(samples)) @ values
    data = np.concatenate(total)
    denom = len(data)*72
    signs = sign_test(data)
    ci = np.quantile(5*samples/denom, [.025, .975])
    significant = int(signs['tail'])*20*len(TESTS) < 1 << (signs['wins']+signs['losses'])
    passed = bool(corrections > harms and signs['wins'] > signs['losses'] and significant and ci[0] > 0)
    return dict(**signs, corrected20=corrections, added20=harms,
                gain_points=5*(corrections-harms)/denom, ci_points=ci.tolist(), passed=passed)


def complete(by_law, full, held):
    pairs = {k: test(held, k, j) for j,k in enumerate(TESTS)}
    checks = {}
    for label, count, base in CHECKS:
        layer = by_law[label]['release']['flips'][str(count)]
        m = layer['methods']
        delta = m['pair']['units20']-m[base]['units20']
        checks[f'{label}_{count}/{base}'] = dict(extra_points=5*delta/layer['mass'],
                                                passed=delta*50 <= layer['mass'])
    clean = by_law['L']['release']['flips']['0']['factors']['gate']
    double = by_law['Q']['release']['flips']['2']['factors']['gate']
    h = clean['honest']
    mechanism = dict(L0_direct_unchanged=not any(clean['edges']['D0_D1'][k][0] for k in ('fix','harm')),
                     L0_accurate_anchor_added=h[3]-h[1],
                     Q2_bit_gain20=double['edges']['A0_A1']['units20'])
    mechanism['replicated'] = bool(mechanism['L0_direct_unchanged'] and h[3]>h[1] and mechanism['Q2_bit_gain20']>0)
    endpoints = {k: pooled(cache, keys) for k,cache,keys in [
        ('primary',held,'QL'), ('secondary',held,'TRJ'), ('unfiltered',full,'QL'),
        ('secondary_unfiltered',full,'TRJ')]}
    m = endpoints['primary']['methods']
    assert all(m[k]['units20']-m['pair']['units20'] == p['corrected20']-p['added20'] for k,p in pairs.items())
    flags = dict(comparisons=all(v['passed'] for v in pairs.values()),
                 safeguards=all(v['passed'] for v in checks.values()),
                 retention=all(v['release']['safety']['passed'] for v in by_law.values()))
    return dict(**endpoints, contrasts=pairs, checks=checks, scores=by_law, flags=flags,
                mechanism=mechanism, replace=all(flags.values()))


def main():
    if not __debug__ or (ROOT/'results.json').exists():
        raise RuntimeError('Score the frozen test outputs once with assertions enabled')
    grid = checked()
    bound = verify()
    by_law, full, held, hashes = {}, {}, {}, {}
    for name in LAWS:
        with np.load(ROOT/f'{name}_potential.npz') as f:
            d = dict(f)
        y = attach(d, grid, name)
        path = ROOT/f'{name}_labels.npz'
        npz(path, **y)
        hashes[path.name] = digest(path)
        assert (y['keep'].reshape(-1, 20).sum(1) == 18).all()
        patterns = grid[name+'_patterns']
        obs = observations(d, y, patterns)
        by_law[name] = one_law(d, y, patterns, obs)
        full[name] = obs
        held[name] = {k: v[y['keep']] for k,v in obs.items()}
        del d, y
    result = complete(by_law, full, held)
    save(ROOT/'results.json', dict(bound=bound, labels=hashes, methods=METHODS, q_percent=RATES, **result))
    print(result['flags'], result['mechanism'], 'Replace', result['replace'])
    print('Score', digest(ROOT/'results.json'))


if __name__ == '__main__':
    main()
