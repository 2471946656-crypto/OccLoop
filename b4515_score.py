"""Pre-specified occurrence-level tables and independent-group tests for B45.15a."""
import math
import numpy as np
from b4514_score import paired
from b4515_grid import ROOT, LAWS, FROZEN, SHARD, N, bank, masks, bits, design, models, save, npz, digest
from b4515_packets import score
from b4515_rank import METHODS, TARGET, PRIMARY


def safety(d):
    m, y = d['mask'], d['truth']
    wrong = ((m == 1) | (m == 2)) & (m != y + 1)
    lost = (m == 0) | wrong
    bad = d['bad_input'] | ~d['available']
    removed = d['true_paths'] & ((d['cuts'] & 3) != 0)
    n = len(m)
    k = int(lost.any((1, 2)).sum())
    # Exact binomial inversion at tail .05/5, not a rate on individual masks.
    if k == 0:
        limit = -math.expm1(math.log(.01) / n)
    elif k == n:
        limit = 1.
    else:
        lo, hi = 0., 1.
        for _ in range(64):
            p = (lo + hi) / 2
            prob = sum(math.comb(n, j) * p**j * (1 - p)**(n - j) for j in range(k + 1))
            if prob < .01:
                hi = p
            else:
                lo = p
        limit = hi
    missing = (d['answers'] < 0).any(-1) | (m == 4) | (y < 0)
    return dict(groups=n, n=m.size, correct=int(((y >= 0) & (m == y + 1)).sum()), ambiguous=int((m == 3).sum()),
                wrong=int(wrong.sum()), empty=int((m == 0).sum()), invalid=int(bad.sum()),
                missing=int(missing.sum()), excluded=int(lost.sum()), lost_groups=k,
                references=int(d['true_paths'].sum()), removed=int(removed.sum()), upper=limit,
                max_error=float(d['max_error'].max()),
                passed=not (k or missing.any() or bad.any() or removed.any() or limit >= .01))


def table(errors, where):
    e = errors[where]
    return dict(n=len(e), errors=dict(zip(METHODS, e.sum(0).astype(int).tolist())))


def diagnose(d, flipped, k):
    timing = d['timing']
    out = {}
    for j, name in enumerate(('classic', 'fit')):
        z = timing[..., j]
        clean, one = z[:, k == 0], z[:, k == 1]
        truth = flipped[k == 1].argmax(1) + 1
        hit = one == truth[None, :, None]
        out[name] = dict(clean=clean.size, spurious=int((clean > 0).sum()), faults=one.size,
                         hit=int(hit.sum()), wrong=int(((one > 0) & ~hit).sum()),
                         missed=int((one == 0).sum()), unavailable=int((one < 0).sum()))
    return out


def by_law(d, law):
    error = (d['answers'] != d['truth'][..., None]) | (d['truth'][..., None] < 0)
    flipped = bits(masks(law))[:, 5:]
    k = flipped.sum(1)
    slot = flipped.argmax(1) + 1
    single = np.broadcast_to((k == 1)[None, :, None], d['fault'].shape)
    records = {}
    # One row in table is one decision, so flatten the world axis too.
    for i in np.unique(k):
        subset = np.broadcast_to((k == i)[None, :, None], single.shape)
        records[str(i)] = table(error, subset)
    slots = {str(i): table(error, single & (slot[None, :, None] == i)) for i in range(1, 5)}
    coincident = single & (d['fault'] == slot[None, :, None])
    aligned = {'same': coincident, 'other': single & ~coincident & (d['fault'] > 0),
               'no_position_fault': single & (d['fault'] == 0)}
    diagnostics = {}
    for name, cond in aligned.items():
        block = error[cond]
        ref = block[:, METHODS.index('fit_drop')]
        keep = block[:, METHODS.index('fit_keep')]
        x = table(error, cond)
        x.update(keep_helped=int((ref & ~keep).sum()), keep_harmed=int((~ref & keep).sum()))
        diagnostics[name] = x
    collision = None
    if law in 'TQ':
        distance = (d['pixel_diff'][:, 0] > 0).sum(1)
        np.testing.assert_array_equal(d['pixel_diff'][:, 0], d['pixel_diff'][:, 1])
        collision = dict(hist=np.bincount(distance, minlength=5).tolist(),
                         balls_overlap=[int((distance <= 2 * r).sum()) for r in (0, 1, 2)],
                         complement_pairs=len(d['seed']) * 16)
        assert all(2 * e == records['2']['n'] for e in records['2']['errors'].values())
    return dict(counts=records, single_slot=slots, position=diagnostics, safety=safety(d),
                location=diagnose(d, flipped, k), collision=collision), error[:, k == 1].reshape(
                    len(error), -1, len(METHODS))


def total(rows, laws, ks, method=None):
    points = [rows[law]['release']['counts'][str(k)] for law in laws for k in ks]
    return sum(p['n'] if method is None else p['errors'][method] for p in points)


def comparison(single):
    error = np.stack([single[law] for law in 'TQ'])
    new = error[..., METHODS.index(TARGET)]
    report = {}
    for i, method in enumerate(PRIMARY):
        diff = paired(error[..., METHODS.index(method)], new, 15100 + i)
        diff.pop('below_one_percent')
        diff['profile'] = diff.pop('learned')
        diff['passed'] = diff['net'] > 0 and 160 * int(diff['tail']) < (1 << diff['nonzero_groups'])
        report[method] = diff
    return report


def summarize(rows, single):
    paired_stats = comparison(single)
    checks = {}
    for laws, ks in [('TQ', [0]), ('RJ', [0, 1])]:
        n = total(rows, laws, ks)
        before = total(rows, laws, ks, 'fit_keep')
        after = total(rows, laws, ks, TARGET)
        checks[laws] = dict(n=n, original=before, profile=after, delta_points=100 * (after - before) / n,
                            passed=(after - before) * 1000 <= n)
    return dict(primary=paired_stats, checks=checks,
                all_eight=all(v['passed'] for v in paired_stats.values()),
                guardrails=all(v['passed'] for v in checks.values()),
                safety=all(v['release']['safety']['passed'] for v in rows.values()))


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    model, ties = models()
    expected = design()
    with np.load(ROOT / 'design.npz') as d:
        for k, v in expected.items():
            np.testing.assert_array_equal(d[k], v)
    rows, single = {}, {}
    for law in LAWS:
        parts = []
        for j in range(N // SHARD):
            with np.load(bank(law, j)) as f:
                raw = dict(f)
            for name in ('keep', 'seed', 'slot'):
                np.testing.assert_array_equal(raw[name], expected[law + '_' + name][j*SHARD:(j+1)*SHARD])
            parts.append(score(raw, law, model, ties))
        data = {k: np.concatenate([b[k] for b in parts]) for k in parts[0]}
        del parts
        npz(ROOT / (law + '.npz'), **data)
        assert np.all(data['keep'].reshape(-1, 20).sum(1) == 18)
        all_rows, _ = by_law(data, law)
        selected = {k: v[data['keep']] for k, v in data.items()}
        report, single[law] = by_law(selected, law)
        rows[law] = dict(release=report, all=all_rows)
        print(law, report['counts']['1'], 'safety', report['safety']['passed'], flush=True)
        del selected, data
    test = summarize(rows, single)
    files = [ROOT / 'design.npz'] + [ROOT / (law + '.npz') for law in LAWS]
    files += [bank(law, i) for law in LAWS for i in range(N // SHARD)]
    save(ROOT / 'results.json', dict(methods=METHODS, target=TARGET, primary_order=PRIMARY,
         prior=FROZEN, sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
         scores=rows, **test))
    print('all_eight, guardrails, safety', test['all_eight'], test['guardrails'], test['safety'])


if __name__ == '__main__':
    main()
