"""B45.15b independent review of stored renderings and conditional decisions.

Uses the earlier reference implementation, not the readback policy or scorer.
"""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from b4514_verify import labels, rescreen, file_hash, basis_motion, replay
from b4515_images import reconstruct, check_pair
from b4515_verify import pixel_to_packet, exact

ROOT = Path('b45/readback')
OLD = Path('b45/arrow')
METHODS = ['query', 'ignore', 'fixed_075', 'fixed_100', 'fixed_125', 'fixed_200',
           'root', 'median', 'root_vote', 'peak', 'repair', 'fit_vote', 'always',
           'tied', 'profile', 'root_same', 'sham']
ROUTES = [m for m in METHODS if m not in ('root_vote', 'fit_vote')]


def read(name):
    return json.loads(name.read_bytes())


def image_review():
    stats = {}
    for law in 'TQRJL':
        n = twins = 0
        for j in range(8):
            with np.load(ROOT / 'bank' / f'{law}_{j:02d}.npz') as raw:
                for data in reconstruct(dict(raw), law):
                    n += data.size
                    if law in 'TQ':
                        radius, count = check_pair(data)
                        assert radius == 2 and count == 16
                        twins += count
        stats[law] = dict(gray=n, images=n // 19200, pairs=twins, different=0)
        print(law, stats[law], flush=True)
    return dict(bound=file_hash(ROOT / 'bound.json'), laws=stats,
                gray=sum(v['gray'] for v in stats.values()),
                equal_pairs=sum(v['pairs'] for v in stats.values()), differences=0)


def repeat(x, codes, f, g, model, ties):
    """Independent address choice, ranking with sort keys, and shared vote execution."""
    valid = (codes & 3) == 0
    assert valid.any(1).all()
    row, col = np.nonzero(valid)
    rate, turn = basis_motion(x, row, col)
    geom = f[row, col, 2] + .32 * f[row, col, 3]
    scale = (np.sqrt(np.sum((x[:, :5, 0] - x[:, :5, 1])**2, axis=2)).mean(1)**2)[row]
    sensors = g[:, 5:, :8]
    ordered = np.sort(sensors, axis=2)
    med = .5 * (ordered[:, :, 3] + ordered[:, :, 4])
    root = g[:, 5:, 1]
    learned = g[:, 5:, 8]
    spread = 1 + sensors.std(axis=2)
    i = np.arange(len(x))

    def address(v):
        return np.argsort(-np.abs(v)/spread, axis=1, kind='stable')[:, 0]

    a, b = address(learned), address(root)
    idx = dict.fromkeys(METHODS, a)
    idx.update(peak=np.argmax(abs(learned), axis=1), median=address(med), root=b, root_vote=b)
    for j in range(4):
        idx[METHODS[2+j]] = np.full(len(x), j, int)
    active = {}
    for key in METHODS:
        if key in ('root_vote', 'fit_vote'):
            continue
        z = root if key in ('root', 'root_same') else med if key == 'median' else learned
        signs = np.sign(z)
        use = (signs.min(1) < signs.max(1))
        if key == 'tied':
            use = (signs == -1).sum(1) == (signs == 1).sum(1)
        if key == 'always':
            use = np.ones(len(x), bool)
        if key in ('repair', 'ignore', 'profile', 'sham'):
            use = np.zeros(len(x), bool)
        active[key] = (z, use)

    def arm(bit):
        picked, predicted = {}, {}
        for key, (z, use) in active.items():
            focus = idx[key]
            measured = z.copy()
            if bit:
                selected = i if key == 'repair' else i[use]
                measured[selected, focus[selected]] *= -1
            first = -np.sign(turn) * np.sign(measured[i, focus])[row] * use[row]
            errors = np.mean((rate - measured[row])**2, axis=1)
            if key == 'profile':
                for k in range(4):
                    v = measured.copy()
                    v[:, k] *= -1
                    errors = np.minimum(errors, np.mean((rate - v[row])**2, axis=1))
            score = geom + scale*errors
            order = np.lexsort((col, col % 2, score, first, row))
            positions = order[np.r_[True, np.diff(row[order]) != 0]]
            picked[key] = col[positions]
            predicted[key] = picked[key] % 2
        # DP costs use exactly one meter each. The two vote groups have
        # separate query addresses and no member can read another group's reply.
        adjusted = g.copy()
        if bit:
            adjusted[i, b+5, :8] *= -1
            adjusted[i, a+5, 8] *= -1
        _, _, dp, pick = replay(x, codes, f, adjusted, model)
        for key, tag in [('root_vote', 'classic'), ('fit_vote', 'fitted')]:
            v = np.column_stack([pick(dp(ties['bases'], ties['ties'][j])) % 2 for j in ties[tag]])
            predicted[key] = (v.sum(1) + .5*v[:, 0]) > .5*v.shape[1]
        return (np.stack([predicted[k] for k in METHODS], 1),
                np.stack([picked[k] for k in ROUTES], 1))

    no, yes = arm(0), arm(1)
    return dict(address=np.column_stack([idx[k] for k in METHODS]),
                potential=np.stack([no[0], yes[0]], 2), routes=np.stack([no[1], yes[1]], 2))

def check_block(out, y, raw, patterns, model, ties, stats):
    n, _, m = raw['counts'].shape[:3]
    def flat(a):
        return a.reshape(-1, *a.shape[3:])
    projected, rates = pixel_to_packet(raw, patterns, model)
    x, g = flat(out['center']), flat(out['reading'])
    for label, v, expected, tol in [('center', x, projected, 1e-11), ('rate', g, rates, 1e-10)]:
        gap = float(np.max(np.abs(v - expected)))
        assert gap <= tol
        stats['max_' + label] = max(stats['max_' + label], gap)
    def copies(name):
        a = raw[name]
        return np.repeat(a[:, None], len(patterns), axis=1).reshape(-1, *a.shape[2:])
    label, ref, good, err = labels(x, copies('actual'), copies('rotation'))
    np.testing.assert_array_equal(label, flat(y['truth']))
    np.testing.assert_array_equal(ref, flat(y['true_paths']))
    np.testing.assert_array_equal(good, flat(y['intended']))
    np.testing.assert_allclose(err, flat(y['max_error']), atol=3e-13, rtol=0)
    assert not y['bad_input'].any() and np.all(err <= .02) and good.any(1).all()
    codes, f, available = rescreen(x)
    assert available.all() and out['available'].all()
    np.testing.assert_array_equal(codes, flat(out['cuts']))
    valid = (codes & 3) == 0
    mask = valid[:, 0::2].any(1).astype(int) + 2 * valid[:, 1::2].any(1)
    np.testing.assert_array_equal(mask, flat(out['mask']))
    assert (mask & (1 << label)).all() and not (ref & ~valid).any()
    result = repeat(x, codes, f, g, model, ties)
    for key, data in result.items():
        np.testing.assert_array_equal(data, flat(out[key]))
        stats[key] += data.size
    stats['packets'] += n * m * len(patterns)
    stats['screened'] += valid.size
    stats['retained'] += int(valid.sum())
    stats['miscompares'] += 0


def branch_data(out, y, patterns, law):
    address = out['address']
    decision = out['potential']
    bit = np.empty_like(address)
    for i, mask in enumerate(patterns):
        for t in range(4):
            bit[:, i][address[:, i] == t] = (mask // 2**t) % 2
    assert np.isin(address, [0, 1, 2, 3]).all()
    np.testing.assert_array_equal(bit, y['reply'])
    chosen = np.where(bit[..., None] == 0, decision, decision[..., ::-1])
    np.testing.assert_array_equal(chosen, y['decisions'])
    assert np.isin(chosen, [0, 1]).all()
    if law in 'TQ':
        np.testing.assert_array_equal(decision[:, ::-1, ::-1], decision)
        np.testing.assert_array_equal(address[:, ::-1, ::-1], address)
        assert (bit + bit[:, ::-1, ::-1] == 1).all()
        assert (y['truth'] + y['truth'][:, ::-1, ::-1] == 1).all()
    return chosen != y['truth'][..., None, None]


def check_metric(report, e):
    z = e.reshape(-1, len(METHODS), 2)
    assert len(z) == report['n']
    for k, method in enumerate(METHODS):
        a = report['methods'][method]
        u = z[:, k, 0]
        v = z[:, k, 1]
        assert u.sum() == a['honest'] and v.sum() == a['inverted']
        assert (u != v).sum() == a['changed']
        assert a['units20'] == 19*u.sum() + v.sum()
        for pct, stored in zip((0, 1, 5, 10, 25, 50), a['error_percent'], strict=True):
            value = (100 - pct)*float(u.mean()) + pct*float(v.mean())
            assert abs(value - stored) < 1e-11


def check_counts(out, y, errors, patterns, report):
    ones = np.array([k.bit_count() for k in patterns])
    for tag, take in [('all', np.ones(len(errors), bool)), ('release', y['keep'])]:
        stats = report[tag]
        for k in np.unique(ones):
            piece = errors[take][:, ones == k]
            record = stats['flips'][str(k)]
            check_metric(record, piece)
            chosen = out['address'][take][:, ones == k, :, 0]
            assert [int((chosen == j).sum()) for j in range(4)] == record['addresses']
            if k == 2:
                # Count responsive good vs bad based on both potential replies,
                # without looking up the companion's order in the archive.
                for j, method in enumerate(METHODS):
                    a, b = np.moveaxis(piece[..., j, :], -1, 0)
                    counters = stats['pairs'][method]
                    assert 2 * counters['both_correct'] == np.count_nonzero(~a & b)
                    assert 2 * counters['both_wrong'] == np.count_nonzero(a & ~b)
                    assert 2 * counters['unresponsive'] == np.count_nonzero(a == b)
                    assert np.all((a.sum((1, 2)) + b.sum((1, 2))) == 12)
        s = stats['safety']
        mask = out['mask'][take]
        assert s['n'] == mask.size and s['groups'] == len(mask)
        assert s['ambiguous'] == (mask == 3).sum() and s['correct'] == (mask != 3).sum()
        assert s['references'] == y['true_paths'][take].sum()
        assert abs((1-s['upper'])**len(mask) - .01) < 1e-12
        assert all(s[k] == 0 for k in ('lost_groups','removed','missing','invalid','empty','wrong','excluded'))
        assert s['passed']


def primary(report, released):
    errors = np.concatenate([released[k][0][:, released[k][1] == 2] for k in 'TQ'])
    check_metric(report['endpoint'], errors)
    table = {}
    for method in METHODS[1:11]:
        baseline = errors[..., METHODS.index(method), :].astype(int)
        candidate = errors[..., 0, :].astype(int)
        change = baseline - candidate
        honest, bad = np.moveaxis(change, -1, 0)
        result = report['contrasts'][method]
        delta = honest.sum((1, 2))
        np.testing.assert_array_equal(delta, -bad.sum((1, 2)))
        numerator, p, n = exact(delta)
        assert (result['tail'], result['p'], result['nonzero_groups']) == (numerator, p, n)
        assert result['corrected20'] == 19*(honest > 0).sum() + (bad > 0).sum()
        assert result['added20'] == 19*(honest < 0).sum() + (bad < 0).sum()
        assert (delta > 0).sum() == result['better_groups'] and (delta < 0).sum() == result['worse_groups']
        assert result['honest_net'] == delta.sum() and result['n'] == honest.size
        assert abs((19*honest.mean() + bad.mean())*5 - result['delta_points']) < 1e-11
        passed = int(numerator) * 200 < (1 << n) and int(delta.sum()) > 0
        assert result['passed'] == passed
        table[method] = dict(p=p, passed=passed)
    assert all(v['passed'] for v in table.values()) == report['all_ten']
    for label, row in report['checks'].items():
        laws, flips = label.split('_')
        pool = []
        for law in laws:
            data, k = released[law]
            block = data[:, np.isin(k, list(map(int, flips)))]
            pool.append(block.reshape(-1, len(METHODS), 2))
        z = np.concatenate(pool)
        def units(v):
            return int((v @ [19, 1]).sum())
        b, a = z[:, 1, :], z[:, 0, :]
        assert units(b) == row['base20'] and units(a) == row['target20']
        assert units(b & ~a) == row['corrected20'] and units(a & ~b) == row['added20']
        assert len(z) == row['n'] and (units(a) - units(b) <= len(z) / 50) == row['passed']
    assert report['guardrails'] == all(v['passed'] for v in report['checks'].values())
    return table


def review():
    report = read(ROOT / 'results.json')
    binding = read(ROOT / 'bound.json')
    assert report['bound'] == file_hash(ROOT / 'bound.json')
    assert report['methods'] == METHODS and binding['routes'] == ROUTES
    for k, h in {**binding['sha256'], **report['labels']}.items():
        assert file_hash(ROOT / k) == h
    for k, h in binding['source'].items():
        assert file_hash(OLD / k) == h
    model, ties = read(OLD / 'model.json'), read(OLD / 'ties.json')
    with np.load(ROOT / 'design.npz') as f:
        grid = dict(f)
    names = 'TQRJL'
    ids = np.concatenate([grid[k + '_seed'] for k in names])
    assert len(np.unique(ids)) == len(ids) == 3200
    for previous in [OLD, OLD.parent / 'turns', OLD.parent / 'turns' / 'guard', OLD.parent / 'polarity']:
        with np.load(previous / 'design.npz') as f:
            for k in f:
                if 'seed' in k:
                    assert not np.intersect1d(ids, f[k]).size
    stats = Counter()
    released = {}
    complete = []
    for law in names:
        patterns = list(range(16)) if law in 'TQ' else [0, 1, 2, 4, 8]
        np.testing.assert_array_equal(patterns, grid[law + '_patterns'])
        with np.load(ROOT / (law + '_potential.npz')) as f:
            out = dict(f)
        with np.load(ROOT / (law + '_labels.npz')) as f:
            y = dict(f)
        assert (y['keep'].reshape(-1, 20).sum(1) == 18).all()
        for name in ('seed', 'keep'):
            np.testing.assert_array_equal(grid[law + '_' + name], y[name])
        for j in range(8):
            s = slice(80*j, 80*(j+1))
            with np.load(ROOT / 'bank' / f'{law}_{j:02d}.npz') as f:
                raw = dict(f)
            for name in ('seed', 'keep', 'slot'):
                np.testing.assert_array_equal(grid[law + '_' + name][s], raw[name])
            for i in range(0, 80, 20):
                p = slice(i, i+20)
                q = slice(80*j+i, 80*j+i+20)
                a = int(raw['counts'][:i].sum())
                b = a + int(raw['counts'][p].sum())
                data = {k:(v[a:b] if k in ('index', 'pixels') else v[p]) for k,v in raw.items()}
                check_block({k:v[q] for k,v in out.items()}, {k:v[q] for k,v in y.items()},
                            data, patterns, model, ties, stats)
        errors = branch_data(out, y, patterns, law)
        check_counts(out, y, errors, patterns, report['scores'][law])
        counts = np.array([m.bit_count() for m in patterns])
        released[law] = (errors[y['keep']], counts)
        if law in 'TQ':
            complete.append(errors[:, counts == 2])
        print(law, stats['packets'], stats['miscompares'], flush=True)
        del out, y
    check_metric(report['unfiltered'], np.concatenate(complete))
    pairs = primary(report, released)
    return dict(source=file_hash(ROOT / 'results.json'), totals=dict(stats), primary=pairs)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    stage = sys.argv[1]
    name, job = {'images': ('image_replay', image_review), 'decisions': ('recheck', review)}[stage]
    result = job()
    (ROOT / (name + '.json')).write_text(json.dumps(result, indent=2) + '\n',
                                         encoding='utf-8', newline='\n')
    print(result.get('totals', result.get('gray')))
