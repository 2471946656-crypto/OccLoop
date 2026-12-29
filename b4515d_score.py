"""B45.15d frozen expectations, paired group signs, calibration and protections."""
from decimal import Decimal, localcontext
import math
import numpy as np
from b4515_grid import npz, save, digest
from b4515_score import safety
from b4515d_bank import checked, ROOT, verify_bank, SPLITS
from b4515d_fit import attach, mass, read_model
from b4515d_policy import METHODS, PREDICTORS, NEW, ends

TESTS = ['ignore', 'anchor', 'guard_dp', 'profile', 'peak', 'root_anchor', 'dp32', 'dp28',
         'static', 'branches', 'responsive', 'mixed']
RATES = [0, 1, 5, 10, 25, 50]
CHECKS = [(k, 0, 'ignore') for k in 'TQRJL'] + [(k, 2, 'anchor') for k in 'TQ']


def select(d, y):
    output = np.concatenate([d['gated'], d['potential']], axis=-2)
    bit = y['reply'][..., None, None]
    return np.where(bit == 0, output, output[..., ::-1])


def expected_events(errors):
    """Three possible outcomes of the responsive policy relative to ignore."""
    before = errors[..., METHODS.index('ignore'), :]
    after = errors[..., METHODS.index('responsive'), :]
    event = np.stack([before & ~after, after & ~before, before == after], axis=-2)
    assert np.all(event.sum(-2) == 1)
    return event @ np.array([.95, .05])


def law_data(d, y, patterns):
    z = y['decisions']
    truth = y['truth']
    e = (z != truth[..., None, None]) | (truth[..., None, None] < 0)
    rates = expected_events(e)
    enabled = d['admit'][..., NEW.index('responsive')]
    assert np.array_equal(enabled, ends(d['potential'])[2])
    p = d['forecast']
    assert (p >= 0).all() and (p <= 1).all() and np.max(abs(p.sum(-1)-1)) < 1e-12
    assert not d['admit'][..., 0][~enabled].any()
    if z.shape[2] == 2:
        np.testing.assert_array_equal(z, z[:, ::-1, ::-1, :, ::-1])
        for k in ('forecast', 'admit', 'address'):
            np.testing.assert_array_equal(d[k], d[k][:, ::-1, ::-1])
    k = np.array([int(v).bit_count() for v in patterns])
    weights = np.broadcast_to(mass(patterns, truth.shape[2])[None, :, None], truth.shape)
    return dict(e=e, prob=p, event=rates, use=d['admit'], mass=weights,
                flips=np.broadcast_to(k[None, :, None], truth.shape))


def compact(rows, weights):
    """Aggregate only within independent groups. All trailing dimensions survive."""
    a = {}
    for key, x in rows.items():
        if key in ('mass', 'flips'):
            continue
        a[key] = np.einsum('ijk,ijk...->i...', weights, x, optimize=False)
    a['n'] = weights.sum((1, 2))
    prob = rows['prob']
    target = rows['event'][..., None, :]
    brier = 1 + (prob*(prob-2*target)).sum(-1)
    a['brier'] = np.einsum('ijk,ijkd->id', weights, brier)
    gate = rows['use'][..., 0]
    a['selected'] = np.einsum('ijk,ijkd->id', weights*gate, rows['event'])
    a['pred_selected'] = np.einsum('ijk,ijkd->id', weights*gate, prob[..., 0, :])
    idx = METHODS.index('ignore')
    change = rows['e'][..., idx:idx+1, :].astype('i1') - rows['e']
    a['rescued'] = np.einsum('ijk,ijkdh->idh', weights, change > 0)
    a['harmed'] = np.einsum('ijk,ijkdh->idh', weights, change < 0)
    return a


def summarize(groups):
    n = int(groups['n'].sum())
    a = {k: v.sum(0) for k, v in groups.items()}
    base = a['e'][METHODS.index('ignore')]
    scores = {}
    for j, method in enumerate(METHODS):
        h, f = map(int, a['e'][j])
        helped, harmed = (int(a[k][j] @ [19, 1]) for k in ('rescued', 'harmed'))
        assert int(base @ [19, 1]) - 19*h - f == helped - harmed
        scores[method] = dict(honest=h, inverted=f, units20=19*h+f,
                              corrected20=helped, added20=harmed,
                              percent=[((100-q)*h + q*f)/n for q in RATES])
    diagnostic = {k: dict(brier=float(a['brier'][j]/n),
                          forecast=(a['prob'][j]/n).tolist()) for j, k in enumerate(PREDICTORS)}
    np.testing.assert_allclose(a['selected'][:2]*20,
                               [scores['gate']['corrected20'], scores['gate']['added20']],
                               rtol=1e-11, atol=1e-8)
    return dict(groups=len(groups['n']), mass=n, methods=scores, forecasts=diagnostic,
                observed=(a['event']/n).tolist(), admitted=dict(zip(NEW, a['use'].tolist())),
                selected=(a['selected']/n).tolist(), predicted_selected=(a['pred_selected']/n).tolist())


def by_law(d, y, rows):
    record = {}
    for cohort, take in [('all', np.ones(len(y['keep']), bool)), ('release', y['keep'])]:
        state = {k: d[k][take] for k in ('mask', 'cuts', 'available')}
        state.update({k: y[k][take] for k in ('truth', 'true_paths', 'bad_input', 'max_error')})
        state['answers'] = y['decisions'][take].reshape(*state['truth'].shape, -1)
        table = {}
        for k in np.unique(rows['flips']):
            weights = (rows['flips'] == k).astype('i8')
            groups = compact(rows, weights)
            table[str(k)] = summarize({key: v[take] for key, v in groups.items()})
        record[cohort] = dict(safety=safety(state), flips=table)
    return record


def sign_test(d):
    win, lose = int((d > 0).sum()), int((d < 0).sum())
    n = win + lose
    tail = min(1 << n, 2*sum(math.comb(n, j) for j in range(min(win, lose)+1)))
    with localcontext() as ctx:
        ctx.prec = 18
        p = str(Decimal(tail) / (1 << n))
    return dict(wins=win, losses=lose, ties=len(d)-n, tail=str(tail), p=p)


def contrast(effects, method, j):
    base = METHODS.index(method)
    rng = np.random.default_rng([451544, j])
    samples = np.zeros(20000, dtype='i8')
    groups = []
    corrected = added = 0
    for law in 'QL':
        table = effects[law]
        d = table['e'][:, base] - table['e'][:, 0]
        delta = d @ [19, 1]
        groups.append(delta)
        vals, counts = np.unique(delta, return_counts=True)
        samples += rng.multinomial(len(d), counts/len(d), size=len(samples)) @ vals
        corrected += int(table['paired_help'][:, j].sum())
        added += int(table['paired_harm'][:, j].sum())
    combined = np.concatenate(groups)
    n = len(combined)*72
    signs = sign_test(combined)
    gain = int(combined.sum())
    assert gain == corrected-added
    ci = np.percentile(5*samples/n, [2.5, 97.5])
    enough = int(signs['tail'])*20*len(TESTS) < 1 << (signs['wins']+signs['losses'])
    return dict(**signs, corrected20=corrected, added20=added, gain_points=5*gain/n,
                ci_points=ci.tolist(), passed=bool(gain > 0 and signs['wins'] > signs['losses']
                                                  and enough and ci[0] > 0))


def weighted(rows):
    w = rows['mass']
    a = compact(rows, w)
    assert (a['n'] == 72).all()
    z = rows['e']
    b = z[..., [METHODS.index(k) for k in TESTS], :]
    target = z[..., :1, :]
    for name, event in [('paired_help', b & ~target), ('paired_harm', ~b & target)]:
        a[name] = np.einsum('ijk,ijkd->id', w, event @ [19, 1])
    return a


def main():
    if not __debug__ or (ROOT/'results.json').exists():
        raise RuntimeError('Run the test scoring once with assertions')
    grid = checked()
    read_model()
    signature = verify_bank('test')
    reports, hashes, held, full = {}, {}, {}, {}
    for law in SPLITS['test']:
        with np.load(ROOT/'test'/f'{law}_potential.npz') as f:
            d = dict(f)
        y = attach('test', law, d, grid)
        y['decisions'] = select(d, y)
        name = ROOT/'test'/f'{law}_labels.npz'
        npz(name, **y)
        hashes[name.name] = digest(name)
        assert (y['keep'].reshape(-1, 20).sum(1) == 18).all()
        rows = law_data(d, y, grid[f'test_{law}_patterns'])
        reports[law] = by_law(d, y, rows)
        groups = weighted(rows)
        full[law] = groups
        held[law] = {k: v[y['keep']] for k, v in groups.items()}
        if law in 'TQ':
            for rec in reports[law].values():
                s = rec['flips']['2']
                assert all(m['honest'] + m['inverted'] == s['mass'] for m in s['methods'].values())
        print(law, reports[law]['release']['safety']['passed'], flush=True)
        del rows, d, y

    def mix(source, laws):
        return summarize({k: np.concatenate([source[law][k] for law in laws]) for k in source[laws[0]]})

    main_score = mix(held, 'QL')
    metric = main_score['forecasts']
    checks = {}
    for law, k, reference in CHECKS:
        t = reports[law]['release']['flips'][str(k)]
        delta = t['methods']['gate']['units20'] - t['methods'][reference]['units20']
        checks[f'{law}_{k}/{reference}'] = dict(extra_points=5*delta/t['mass'],
                                               passed=delta*50 <= t['mass'])
    pairs = {name: contrast(held, name, j) for j, name in enumerate(TESTS)}
    flags = dict(comparisons=all(v['passed'] for v in pairs.values()),
                 safeguards=all(v['passed'] for v in checks.values()),
                 forecasts=all(metric['gate']['brier'] < metric[tag]['brier']
                               for tag in ('static', 'constant')),
                 safety=all(v['release']['safety']['passed'] for v in reports.values()))
    save(ROOT/'results.json', dict(bound=signature, model=digest(ROOT/'model.json'), labels=hashes,
         methods=METHODS, q_percent=RATES, classes=['correct', 'harm', 'unchanged'],
         primary=main_score, secondary=mix(held, 'TRJ'), unfiltered=mix(full, 'QL'),
         checks=checks, contrasts=pairs, scores=reports, flags=flags, replace=all(flags.values())))
    print(flags, flush=True)


if __name__ == '__main__':
    main()
