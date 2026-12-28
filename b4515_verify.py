"""Independent packet, path, timing and inference audit of B45.15a.

The original decision helpers and scoring implementation are not imported.
Reuse B45.14 audit code for camera moments, constrained trajectories and
the earlier frozen controls. Explicitly minimize five timing hypotheses.
"""
from collections import Counter
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
import numpy as np
from b4514_verify import file_hash, camera, gauges, rescreen, labels, replay, basis_motion

ROOT = Path('b45/polarity')
METHODS = ['position', 'learned', 'skip_net', 'classic_keep', 'classic_profile', 'classic_trim',
           'classic_majority', 'fit_keep', 'fit_profile', 'fit_trim', 'fit_majority', 'fit_drop',
           'fit_delete', 'fit_omitted_profile', 'classic_vote', 'fit_vote']
CONTROLS = ['fit_keep', 'classic_profile', 'classic_vote', 'fit_vote', 'classic_trim',
            'fit_trim', 'classic_majority', 'fit_majority']
ORD = np.argsort(np.arange(24) % 2, kind='stable')


def exact(d):
    """Multiply generating polynomials by absolute group error change."""
    coeff = np.array([1], dtype=object)
    n = 0
    for weight, count in sorted(Counter(map(int, abs(d))).items()):
        if weight:
            term = np.zeros(1 + weight * count, dtype=object)
            term[::weight] = [math.comb(count, k) for k in range(count + 1)]
            coeff = np.convolve(coeff, term)
            n += count
    tail = sum(v for i, v in enumerate(coeff) if abs(2*i - len(coeff) + 1) >= abs(sum(d)))
    with localcontext() as ctx:
        ctx.prec = 18
        return str(tail), str(Decimal(tail) / Decimal(2**n)), n


def reconstruct(x, cuts, features, g, model, ties):
    old, routes, dp, pick = replay(x, cuts, features, g, model)
    possible = (cuts & 3) == 0
    i, j = np.nonzero(possible)
    motion, direction = basis_motion(x, i, j)
    geom = features[i, j, 2] + .32 * features[i, j, 3]
    diameter = np.linalg.norm(x[:, :5, 1] - x[:, :5, 0], axis=-1).mean(1)
    scale = diameter[i]**2
    decisions = dict(position=routes[:, 1], learned=routes[:, 5], skip_net=routes[:, 8])
    inferred = []
    index = np.full(possible.shape, -1, int)
    index[i, j] = np.arange(len(i))
    for tag, sensor in [('classic', 1), ('fit', 8)]:
        z = g[i, 5:, sensor]
        loss = []
        for k in range(5):
            adjust = z.copy()
            if k:
                adjust[:, k - 1] *= -1
            loss.append(np.square(adjust - motion).mean(1))
        values = np.column_stack(loss)
        start = geom + scale * values[:, 0]
        decisions[tag + '_keep'] = pick(start)
        fit = pick(geom + scale * values.min(1))
        decisions[tag + '_profile'] = fit
        loc = index[np.arange(len(x)), fit]
        assert np.all(loc >= 0)
        inferred.append(values[loc].argmin(1))
        residual = (z - motion)**2
        trimmed = np.sort(residual, axis=1)[:, :3].mean(1)
        decisions[tag + '_trim'] = pick(geom + scale * trimmed)
        # Lexicographic minimization: agreement, energy, exit, path.
        majority = np.sign(direction) * ((z > 0).sum(1) - (z < 0).sum(1))
        order = np.lexsort((j, j % 2, start, -majority, i))
        first = np.r_[True, np.diff(i[order]) != 0]
        decisions[tag + '_majority'] = j[order[first]]
        if tag == 'fit':
            skip = j // 8
            remaining = residual[skip[:, None] != np.arange(4)].reshape(-1, 3)
            decisions['fit_drop'] = pick(geom + scale * remaining.mean(1))
            decisions['fit_delete'] = pick(geom + scale * remaining.sum(1) * .25)
            opt = np.minimum(values[:, 0], values[np.arange(len(j)), skip + 1])
            decisions['fit_omitted_profile'] = pick(geom + scale * opt)
    paths = np.column_stack([decisions[m] for m in METHODS[:-2]])
    table = np.column_stack([pick(dp(ties['bases'], item)) % 2 for item in ties['ties']])
    np.testing.assert_array_equal(old[:, 4], paths[:, 3] % 2)
    np.testing.assert_array_equal(table[:, ties['fitted'][0]], paths[:, 7] % 2)
    votes = []
    for group in ('classic', 'fitted'):
        sub = table[:, ties[group]]
        votes.append(sub.sum(1) + sub[:, 0] * .5 > sub.shape[1] / 2)
    return np.column_stack([paths % 2, *votes]), paths, np.column_stack(inferred)


def pixel_to_packet(f, pattern, model):
    n, _, w = f['counts'].shape[:3]
    counts = f['counts'].reshape(-1, 9, 2)
    h = np.repeat(f['hom'], 2 * w, axis=0)
    outputs = []
    at = 0
    for r in range(0, len(counts), 16):
        v = counts[r:r + 16]
        end = at + int(v.sum())
        outputs.append(camera(v, f['index'][at:end], f['pixels'][at:end], h[r:r+16]))
        at = end
    assert at == len(f['pixels']) == len(f['index'])
    # Fill a fresh copy from execution zero. Replace only the indexed windows.
    def mix(pieces):
        a = np.concatenate(pieces)
        pair = a.reshape(n, 2, w, 9, *a.shape[2:])
        value = np.repeat(pair[:, :1], len(pattern), axis=1)
        for k, code in enumerate(pattern):
            for slot in range(4):
                if (code >> slot) % 2:
                    value[:, k, :, 5 + slot] = pair[:, 1, :, 5 + slot]
        return value.reshape(-1, *a.shape[1:])
    x, diff, info = [mix(pieces) for pieces in zip(*outputs)]
    width, cmd = (np.repeat(f[k], w * len(pattern), axis=0) for k in ['width', 'polarity'])
    return x, gauges(diff, info, width, cmd, model)


def check_block(data, f, pattern, model, ties, stats):
    n, _, w = f['counts'].shape[:3]
    def flat(name):
        a = data[name]
        return a.reshape(-1, *a.shape[3:])
    def copy(key):
        a = f[key]
        return np.repeat(a[:, None], len(pattern), axis=1).reshape(-1, *a.shape[2:])
    x, g = pixel_to_packet(f, pattern, model)
    for value, key, tol in [(x, 'center', 1e-11), (g, 'reading', 1e-10)]:
        diff = float(abs(value - flat(key)).max())
        assert diff < tol
        stats['max_' + key] = max(diff, stats['max_' + key])
    # Use archived binary64 coordinates at the operator boundary after comparison.
    x, g = flat('center'), flat('reading')
    y, ref, true, worst = labels(x, copy('actual'), copy('rotation'))
    np.testing.assert_array_equal(y, flat('truth'))
    np.testing.assert_array_equal(ref, flat('true_paths'))
    np.testing.assert_array_equal(true, flat('intended'))
    np.testing.assert_allclose(worst, flat('max_error'), atol=2e-13, rtol=0)
    assert np.all(worst <= .02) and true.any(1).all() and not data['bad_input'].any()
    rot = copy('rotation')
    np.testing.assert_array_equal(np.where(rot.any(1), abs(rot).argmax(1)-4, 0), flat('fault'))
    codes, features, available = rescreen(x)
    np.testing.assert_array_equal(codes, flat('cuts'))
    assert available.all() and data['available'].all()
    possible = (codes & 3) == 0
    candidate = possible[:, ::2].any(1).astype(int) + 2 * possible[:, 1::2].any(1)
    np.testing.assert_array_equal(candidate, flat('mask'))
    assert (candidate & (1 << y)).all() and not (ref & ~possible).any()
    ans, path, guess = reconstruct(x, codes, features, g, model, ties)
    for z, key in [(ans, 'answers'), (path, 'routes'), (guess, 'timing')]:
        stats[key] += z.size
        stats[key + '_differences'] += int((z != flat(key)).sum())
        np.testing.assert_array_equal(z, flat(key))
    stats['packets'] += n * len(pattern) * w
    stats['screened'] += possible.size
    stats['paths'] += int(possible.sum())

def ledger(d, law, report, codes):
    k = np.array([m.bit_count() for m in codes])
    idx = np.flatnonzero(k == 1)
    error = d['answers'] != d['truth'][..., None]
    assert (d['answers'] >= 0).all() and np.all((d['truth'] == 0) | (d['truth'] == 1))
    for name, rows in [('all', np.ones(len(error), bool)), ('release', d['keep'])]:
        part = report[name]
        errs = error[rows]
        def compare(item, array):
            array = array.reshape(-1, len(METHODS))
            assert len(array) == item['n']
            for j, method in enumerate(METHODS):
                assert item['errors'][method] == array[:, j].sum()
        for q in np.unique(k):
            compare(part['counts'][str(q)], errs[:, k == q])
        for t, col in enumerate(idx):
            compare(part['single_slot'][str(t + 1)], errs[:, col])
        positions = d['fault'][rows][:, idx]
        joint = positions == np.arange(1, 5)[None, :, None]
        for block, sel in [('same', joint), ('other', (positions > 0) & ~joint),
                           ('no_position_fault', positions == 0)]:
            item = part['position'][block]
            array = errs[:, idx][sel]
            compare(item, array)
            drop, keep = (array[:, METHODS.index(z)] for z in ['fit_drop', 'fit_keep'])
            assert item['keep_helped'] == np.count_nonzero(drop & ~keep)
            assert item['keep_harmed'] == np.count_nonzero(keep & ~drop)
        for j, label in enumerate(('classic', 'fit')):
            a = part['location'][label]
            pos = d['timing'][rows][..., j]
            assert int(np.count_nonzero(pos[:, 0])) == a['spurious']
            hit = pos[:, idx] == np.arange(1, 5)[None, :, None]
            assert a['hit'] == hit.sum() and a['missed'] == (pos[:, idx] == 0).sum()
            assert a['wrong'] == hit.size - a['missed'] - a['hit'] and not a['unavailable']
        mask = d['mask'][rows]
        risk = part['safety']
        assert risk['n'] == mask.size and risk['ambiguous'] == (mask == 3).sum()
        assert risk['correct'] == (mask != 3).sum()
        assert risk['references'] == d['true_paths'][rows].sum()
        assert all(risk[key] == 0 for key in ['excluded', 'removed', 'missing', 'lost_groups',
                                              'empty', 'wrong', 'invalid'])
        assert abs((1 - risk['upper'])**len(mask) - .01) < 1.e-12
        if law in 'TQ':
            assert np.array_equal(d['answers'][rows], d['answers'][rows][:, ::-1, ::-1])
            assert np.all(d['truth'][rows] + d['truth'][rows][:, ::-1, ::-1] == 1)
            assert np.all((errs[:, k == 2].sum((1, 2)) == 6))
    return error[d['keep']][:, idx]


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    report = json.loads((ROOT / 'results.json').read_bytes())
    assert report['methods'] == METHODS and report['primary_order'] == CONTROLS
    for p, signature in report['sha256'].items():
        assert file_hash(ROOT / p) == signature
    prior = ROOT.parent / 'arrow'
    for p, signature in report['prior'].items():
        assert file_hash(prior / p) == signature
    model, ties = (json.loads((prior / (name + '.json')).read_bytes()) for name in ('model', 'ties'))
    with np.load(ROOT / 'design.npz') as f:
        design = dict(f)
    seeds = np.concatenate([design[k + '_seed'] for k in 'TQRJL'])
    assert len(np.unique(seeds)) == len(seeds) == 3200
    for old in [prior, ROOT.parent / 'turns', ROOT.parent / 'turns' / 'guard']:
        with np.load(old / 'design.npz') as f:
            for k in f.files:
                if 'seed' in k:
                    assert not np.intersect1d(f[k], seeds).size
    checks, single = {}, {}
    for law in 'TQRJL':
        patterns = list(range(16)) if law in 'TQ' else [0, 1, 2, 4, 8]
        np.testing.assert_array_equal(patterns, design[law + '_patterns'])
        with np.load(ROOT / (law + '.npz')) as f:
            d = dict(f)
        for key in ('keep', 'seed'):
            np.testing.assert_array_equal(d[key], design[law + '_' + key])
        assert (d['keep'].reshape(-1, 20).sum(1) == 18).all()
        stats = Counter()
        for j in range(8):
            s = slice(80*j, 80*j + 80)
            with np.load(ROOT / 'bank' / f'{law}_{j:02d}.npz') as f:
                raw = dict(f)
            for key in ('seed', 'slot', 'keep'):
                np.testing.assert_array_equal(raw[key], design[law + '_' + key][s])
            # Limit peak memory when independently screening all 24 paths.
            for first in range(0, 80, 20):
                part = slice(first, first + 20)
                sl = slice(j*80 + first, j*80 + first + 20)
                a = int(raw['counts'][:first].sum())
                b = a + int(raw['counts'][part].sum())
                chunk = {k: (v[a:b] if k in ('index', 'pixels') else v[part]) for k, v in raw.items()}
                check_block({k: v[sl] for k, v in d.items()}, chunk, patterns, model, ties, stats)
        single[law] = ledger(d, law, report['scores'][law], patterns)
        checks[law] = dict(stats)
        print(law, dict(stats), flush=True)
        del d
    first = np.concatenate([single[law] for law in 'TQ'])
    main_errors = first[..., METHODS.index('fit_profile')]
    cross = {}
    for name in CONTROLS:
        base = first[..., METHODS.index(name)]
        change = base.astype(int) - main_errors.astype(int)
        delta = change.sum((1, 2))
        ref = report['primary'][name]
        tail, p, n = exact(delta)
        assert (tail, p, n) == (ref['tail'], ref['p'], ref['nonzero_groups'])
        assert (delta.sum() > 0 and 160 * int(tail) < (1 << n)) == ref['passed']
        assert ref['net'] == change.sum() and ref['reference'] == base.sum()
        assert ref['helped'] == (change > 0).sum() and ref['harmed'] == (change < 0).sum()
        assert (delta > 0).sum() == ref['better_groups'] and (delta < 0).sum() == ref['worse_groups']
        cross[name] = dict(net=int(delta.sum()), p=p, passed=ref['passed'])
    totals = {k: sum(c[k] for c in checks.values()) for k in checks['T'] if not k.startswith('max_')}
    output = dict(source=file_hash(ROOT / 'results.json'), checks=checks, totals=totals, primary=cross)
    print(totals)
    (ROOT / 'recheck.json').write_text(json.dumps(output, indent=2) + '\n',
                                       encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
