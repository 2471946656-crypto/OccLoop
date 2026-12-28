"""Reconstruct B45.15c with reference camera, motion, assignment and voting routines.

Run 'images' for an independent trajectory integral. Run 'decisions' to
reproduce the conditional tables and compare the grouped tests and guards.
The B45.15c policy and scorer are not imported.
"""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np
from b4514_verify import file_hash, labels, rescreen, basis_motion, replay
from b4515_images import reconstruct, check_pair
from b4515_verify import pixel_to_packet, exact

ROOT = Path('b45/local')
PREVIOUS = Path('b45/arrow')
ROUTES = ['split', 'peak', 'local', 'split_net', 'guard_dp', 'direct', 'anchor',
          'ignore', 'profile', 'root_split', 'median_split', 'root_peak', 'root_anchor']
METHODS = ROUTES + ['dp32', 'dp28']
NAMES = 'TQRJL'
IDENTICAL = np.testing.assert_array_equal


def read(file):
    return json.loads(file.read_bytes())


def images():
    laws = {}
    for name in NAMES:
        gray = pairs = 0
        for j in range(8):
            with np.load(ROOT / 'bank' / f'{name}_{j:02d}.npz') as f:
                for observed in reconstruct(dict(f), name):
                    gray += observed.size
                    if name in 'TQ':
                        radius, count = check_pair(observed)
                        assert (radius, count) == (2, 16)
                        pairs += count
        laws[name] = dict(gray=gray, images=gray//19200, pairs=pairs, differences=0)
        print(name, laws[name], flush=True)
    return dict(bound=file_hash(ROOT / 'bound.json'), laws=laws,
                gray=sum(t['gray'] for t in laws.values()),
                images=sum(t['images'] for t in laws.values()),
                pairs=sum(t['pairs'] for t in laws.values()), differences=0)


def reconstruct_policy(x, cuts, feats, g, model, ties):
    valid = (cuts & 3) == 0
    row, col = np.where(valid)
    rate, turn = basis_motion(x, row, col)
    fit = g[:, 5:, 8]
    root = g[:, 5:, 1]
    sensors = np.sort(g[:, 5:, :8], axis=2)
    median = .5 * (sensors[:, :, 3] + sensors[:, :, 4])
    address = np.argsort(-abs(fit), axis=1, kind='stable')[:, 0]
    ix = np.arange(len(x))
    q = address[row]
    oriented = np.sign(rate[np.arange(len(row)), q])
    table = np.zeros(valid.shape)
    table[row, col] = oriented
    signs = np.zeros((len(x), 2))
    for k in (0, 1):
        agree = table[:, k::2].sum(1)
        count = valid[:, k::2].sum(1)
        signs[:, k] = np.where(abs(agree) == count, np.sign(agree), 0)
    distinct = abs(signs[:, 0] - signs[:, 1]) == 2
    geom = feats[row, col, 2] + .32*feats[row, col, 3]
    # The 2x residual coefficient multiplies HALF the squared mean separation.
    strength = np.linalg.norm(x[:, :5, 0] - x[:, :5, 1], axis=-1).mean(1)[row]**2

    def branch(bit):
        z = g.copy()
        z[ix, address+5, :] *= 1 - 2*bit
        _, _, dp, pick = replay(x, cuts, feats, z, model)
        votes = []
        for tag in ('classic', 'fitted'):
            a = np.column_stack([pick(dp(ties['bases'], ties['ties'][j])) % 2 for j in ties[tag]])
            votes.append((a.sum(1) + .5*a[:, 0]) > len(ties[tag])/2)
        choices = []
        for name in ROUTES:
            a = root if name.startswith('root') else median if name == 'median_split' else fit
            sign = np.sign(a)
            active = sign.max(1) != sign.min(1)
            if name in ('anchor', 'root_anchor', 'direct'):
                active = np.ones(len(a), bool)
            if name in ('profile', 'ignore'):
                active = np.zeros(len(a), bool)
            corrected = a.copy()
            selected = ix[active]
            corrected[selected, address[selected]] *= 1 - 2*bit
            v = corrected[row]
            cost = ((rate - v)**2).mean(1)
            if name in ('anchor', 'root_anchor'):
                # Compare all eight allowed combinations, independent of the analytic minimum.
                other = (q[:, None] + np.arange(1, 4)) % 4
                for config in product((-1, 1), repeat=3):
                    trial = v.copy()
                    trial[np.arange(len(v))[:, None], other] *= np.array(config)
                    cost = np.minimum(cost, ((rate - trial)**2).mean(1))
            if name == 'profile':
                for k in range(4):
                    trial = v.copy()
                    trial[:, k] *= -1
                    cost = np.minimum(cost, ((rate - trial)**2).mean(1))
            align = np.zeros(len(row))
            if name in ('peak', 'root_peak', 'split_net'):
                align = np.sign(turn)
            if name in ('local', 'split', 'root_split', 'median_split'):
                align = oriented
            if 'split' in name:
                align = np.where(distinct[row], align, 0)
            priority = align * np.sign(corrected[ix, address])[row] * active[row]
            ordered = np.lexsort((col, col % 2, geom + strength*cost, -priority, row))
            winners = ordered[np.r_[True, np.diff(row[ordered]) != 0]]
            choices.append(col[winners])
        path = np.column_stack(choices)
        return np.column_stack([path % 2, *votes]), path
    a, b = branch(0), branch(1)
    return dict(address=address, signs=signs, potential=np.stack((a[0], b[0]), -1),
                routes=np.stack((a[1], b[1]), -1))


def check_block(d, raw, patterns, model, ties, count):
    def flat(key):
        v = d[key]
        return v.reshape(-1, *v.shape[3:])

    def repeat(key):
        a = raw[key]
        return np.repeat(a[:, None], len(patterns), axis=1).reshape(-1, *a.shape[2:])

    position, measured = pixel_to_packet(raw, patterns, model)
    x, g = flat('center'), flat('reading')
    for name, delta, tol in [('position', x - position, 1e-11), ('rate', g - measured, 1e-10)]:
        diff = float(abs(delta).max())
        assert diff < tol
        count['max_' + name] = max(diff, count['max_' + name])
    y, ref, intended, worst = labels(x, repeat('actual'), repeat('rotation'))
    IDENTICAL(y, flat('truth'))
    IDENTICAL(ref, flat('true_paths'))
    IDENTICAL(intended, flat('intended'))
    np.testing.assert_allclose(worst, flat('max_error'), rtol=0, atol=2e-13)
    assert intended.any(1).all() and np.all(worst <= .02) and not d['bad_input'].any()
    rotation = repeat('rotation')
    IDENTICAL(np.where(rotation.any(1), abs(rotation).argmax(1)-4, 0), flat('fault'))
    codes, f, available = rescreen(x)
    assert available.all() and d['available'].all()
    IDENTICAL(codes, flat('cuts'))
    valid = (codes & 3) == 0
    mask = valid[:, ::2].any(1).astype(int) + 2*valid[:, 1::2].any(1)
    IDENTICAL(mask, flat('mask'))
    assert ((mask & (1 << y)) != 0).all() and not (ref & ~valid).any()
    reconstructed = reconstruct_policy(x, codes, f, g, model, ties)
    for k, v in reconstructed.items():
        IDENTICAL(flat(k), v)
        count[k] += v.size
    signed = np.sign(repeat('target')[np.arange(len(x)), reconstructed['address']+5])
    IDENTICAL(flat('physical'), signed)
    count['packets'] += len(x)
    count['screened'] += valid.size
    count['retained'] += int(valid.sum())


def check_arms(d, patterns, name):
    q = d['address']
    predicted = d['potential']
    bit = np.zeros_like(q)
    for j, pattern in enumerate(patterns):
        for i in range(4):
            bit[:, j][q[:, j] == i] = pattern // (2**i) % 2
    IDENTICAL(bit, d['reply'])
    assert np.isin(q, [0, 1, 2, 3]).all()
    assert np.isin(predicted, [0, 1]).all()
    chosen = np.take_along_axis(predicted, (np.arange(2) ^ bit[..., None, None]), axis=-1)
    IDENTICAL(chosen, d['decisions'])
    if name in 'TQ':
        for field in ('address', 'potential', 'routes', 'signs', 'mask'):
            IDENTICAL(d[field], d[field][:, ::-1, ::-1])
        assert (bit + bit[:, ::-1, ::-1] == 1).all()
        assert (d['truth'] + d['truth'][:, ::-1, ::-1] == 1).all()
    return chosen != d['truth'][..., None, None]


def check_metric(block, e):
    z = e.reshape(-1, len(METHODS), 2)
    assert block['n'] == len(z)
    for j, name in enumerate(METHODS):
        row = block['methods'][name]
        u, v = z[:, j].T
        assert u.sum() == row['honest'] and v.sum() == row['inverted']
        assert (u != v).sum() == row['changed']
        assert row['units20'] == 19*u.sum() + v.sum()
        for f, expected in zip((0, 1, 5, 10, 25, 50), row['percent'], strict=True):
            assert abs(((100-f)*u.mean() + f*v.mean()) - expected) < 1e-11


def check_law(d, error, flips, report):
    for tag, subset in [('all', np.ones(len(error), bool)), ('release', d['keep'])]:
        stats = report[tag]
        m = d['mask'][subset]
        r = stats['safety']
        assert (r['n'], r['groups']) == (m.size, len(m))
        assert r['ambiguous'] == (m == 3).sum() and r['correct'] == (m != 3).sum()
        assert r['references'] == d['true_paths'][subset].sum()
        assert abs((1-r['upper'])**len(m) - .01) < 1e-12
        assert all(r[z] == 0 for z in ('empty','wrong','invalid','missing','excluded','removed','lost_groups'))
        assert r['passed']
        for count, group in stats['flips'].items():
            select = flips == int(count)
            part = error[subset][:, select]
            check_metric(group, part)
            if count == '2':
                assert (part.sum((1, 2, 4)) == 12).all()
            def take(field):
                a = d[field][subset][:, select]
                return a.reshape(-1, *a.shape[3:])
            q = take('address')
            IDENTICAL(np.bincount(q, minlength=4), group['addresses'])
            s = take('signs')
            a = np.sign(take('reading')[:, 5:, 8])
            active = (a != a[:, :1]).any(1)
            split = abs(s[:, 0] - s[:, 1]) == 2
            direction = a[np.arange(len(q)), q] * np.where(take('reply'), -1, 1)
            good = direction == take('physical')
            miss = part.reshape(-1, len(METHODS), 2)
            wrong, inverted = miss[:, 0].T
            old = miss[:, 1, 0]
            expected = s[np.arange(len(q)), take('truth')]
            cases = dict(all=np.ones(len(q), bool), inactive=~active,
                         active_split=active & split, active_other=active & ~split)
            for code, rows in cases.items():
                def total(v):
                    return int(v[rows].sum())
                row = dict(n=int(rows.sum()), separated=total(split),
                           decisive=total(wrong ^ inverted), override=total(wrong ^ miss[:, 4, 0]),
                           zero=total((direction*take('physical')) == 0), honest_wrong=total(wrong),
                           wrong_sign_correct=total(good & wrong), right_sign_correct=total(good & ~wrong),
                           separated_true_opposite=total(split & (expected != take('physical'))),
                           peak_honest_wrong=total(old), peak_fixed=total(~wrong & old),
                           peak_harmed=total(wrong & ~old))
                assert row == group['mechanism'][code]


def contrasts(record, released):
    def pool(key):
        names, k = key.split('_')
        block = []
        for law in names:
            err, flips = released[law]
            part = np.concatenate([err[:, flips == int(i)] for i in k], axis=1)
            block.append(part.reshape(len(err), -1, len(METHODS), 2))
        return np.concatenate(block)

    for key, v in record['endpoints'].items():
        check_metric(v, pool(key))
    checked = {}
    for table in ('comparisons', 'checks'):
        for pair, result in record[table].items():
            key, label = pair.split('/')
            z = pool(key)
            a, b = z[:, :, 0], z[:, :, METHODS.index(label)]
            diff = b.astype(int) - a
            d = 19*diff[:, :, 0].sum(1) + diff[:, :, 1].sum(1)
            def units(x):
                return (x @ [19, 1]).sum()
            assert result['target20'] == units(a) and result['baseline20'] == units(b)
            assert result['corrected20'] == units(diff > 0) and result['added20'] == units(diff < 0)
            assert result['n'] == len(z)*z.shape[1]
            assert result['within_limit'] == (-d.sum()*50 <= result['n'])
            assert abs(result['gain_points']-5*d.sum()/result['n']) < 1e-11
            if table == 'checks':
                continue
            if key == 'TQ_2':
                assert (d == 18*diff[:, :, 0].sum(1)).all()
                d = diff[:, :, 0].sum(1)
            numerator, p, n = exact(d)
            assert (result['tail'], result['p'], result['nonzero']) == (numerator, p, n)
            assert (result['better'], result['worse']) == ((d > 0).sum(), (d < 0).sum())
            assert result['groups'] == len(d)
            assert result['passed'] == (int(numerator)*200 < 2**n and int(d.sum()) > 0)
            checked[pair] = p
    assert len(checked) == 10 and len(record['checks']) == 13
    assert record['all_ten'] == all(t['passed'] for t in record['comparisons'].values())
    assert record['guardrails'] == all(t['within_limit'] for t in record['checks'].values())
    return checked


def decisions():
    record = read(ROOT / 'results.json')
    binding = read(ROOT / 'bound.json')
    assert binding['methods'] == METHODS == record['methods']
    assert binding['routes'] == ROUTES and record['target'] == METHODS[0]
    assert record['bound'] == file_hash(ROOT / 'bound.json')
    for name, h in binding['source'].items():
        assert file_hash(PREVIOUS / name) == h
    for name, h in {**binding['sha256'], **record['labels']}.items():
        assert file_hash(ROOT / name) == h
    model = read(PREVIOUS / 'model.json')
    ties = read(PREVIOUS / 'ties.json')
    with np.load(ROOT / 'design.npz') as f:
        grid = dict(f)
    seeds = np.concatenate([grid[k+'_seed'] for k in NAMES])
    assert len(np.unique(seeds)) == len(seeds) == 3200
    prior = []
    for file in ROOT.parent.rglob('design.npz'):
        if file.parent != ROOT:
            with np.load(file) as f:
                prior.extend(f[k].ravel() for k in f if 'seed' in k.lower())
    assert not np.intersect1d(seeds, np.concatenate(prior)).size
    count = Counter()
    released = {}
    complete = []
    for name in NAMES:
        patterns = list(range(16)) if name in 'TQ' else [0, 1, 2, 4, 8]
        IDENTICAL(grid[name+'_patterns'], patterns)
        with np.load(ROOT / f'{name}_potential.npz') as x, np.load(ROOT / f'{name}_labels.npz') as y:
            d = {**dict(x), **dict(y)}
        assert (d['keep'].reshape(32, 20).sum(1) == 18).all()
        for key in ('seed', 'keep'):
            IDENTICAL(d[key], grid[name+'_'+key])
        for j in range(8):
            with np.load(ROOT / 'bank' / f'{name}_{j:02d}.npz') as f:
                raw = dict(f)
            s = slice(80*j, 80*j+80)
            for k in ('seed', 'keep', 'slot'):
                IDENTICAL(raw[k], grid[name+'_'+k][s])
            for i in range(0, 80, 20):
                part = slice(i, i+20)
                batch = slice(80*j+i, 80*j+i+20)
                start = int(raw['counts'][:i].sum())
                stop = start + int(raw['counts'][part].sum())
                packet = {k: v[start:stop] if k in ('index', 'pixels') else v[part]
                          for k, v in raw.items()}
                check_block({k: v[batch] for k, v in d.items()}, packet, patterns, model, ties, count)
        error = check_arms(d, patterns, name)
        flips = np.array([m.bit_count() for m in patterns])
        check_law(d, error, flips, record['scores'][name])
        released[name] = error[d['keep']], flips
        if name in 'TQ':
            complete.append(error[:, flips == 2])
        if name == 'J':
            check_metric(record['unfiltered']['J_01'], error)
        print(name, count['packets'], flush=True)
        del d
    check_metric(record['unfiltered']['TQ_2'], np.concatenate(complete))
    tests = contrasts(record, released)
    assert record['safety']
    return dict(source=file_hash(ROOT / 'results.json'), totals=dict(count),
                exact_p=tests, differences=0)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    step = sys.argv[1]
    name, job = {'images': ('image_replay', images), 'decisions': ('recheck', decisions)}[step]
    result = job()
    (ROOT / (name + '.json')).write_text(json.dumps(result, indent=2) + '\n',
                                        encoding='utf-8', newline='\n')
    print(result.get('totals', result.get('images')))
