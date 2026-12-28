"""Exact two-branch scoring for one noisy status read, OccLoop B45.15b."""
import json
import numpy as np
from b4514_packets import references
from b4514_score import paired
from b4515_score import safety
from b4515b_grid import ROOT, LAWS, N, SHARD, FROZEN, raw_path, checked, save, npz, digest
from b4515b_policy import TARGET, METHODS, TESTS, answer

PERCENT = [0, 1, 5, 10, 25, 50]
CHECKS = [('TQ', (0,)), ('TQ', (1,)), ('RJ', (0, 1)), ('L', (0,)), ('L', (1,))]
MAIN, BASE = METHODS.index(TARGET), METHODS.index('ignore')


def attach(d, spec, law):
    patterns = spec[law + '_patterns']
    m = len(patterns)
    fields = ('seed', 'slot', 'keep', 'actual', 'rotation', 'envelope')
    parts = []
    for j in range(N // SHARD):
        with np.load(raw_path(law, j)) as f:
            parts.append({k: f[k] for k in fields})
    raw = {k: np.concatenate([v[k] for v in parts]) for k in fields}
    for k in ('seed', 'slot', 'keep'):
        np.testing.assert_array_equal(raw[k], spec[law + '_' + k])
    n, _, w = d['mask'].shape
    v = dict(center=d['center'].reshape(-1, 9, 2, 2),
             envelope=np.repeat(raw['envelope'], m * w, 0))
    for k in ('actual', 'rotation'):
        a = raw[k]
        v[k] = np.repeat(a[:, None], m, axis=1).reshape(-1, *a.shape[2:])
    truth = references(v)
    ref = {k: z.reshape(n, m, w, *z.shape[1:]) for k, z in truth.items()}
    address = d['address']
    assert ((address >= 0) & (address < 4)).all()
    reply = ((patterns[None, :, None, None] >> address) & 1).astype('i1')
    selected = np.stack([answer(d, reply), answer(d, 1 - reply)], axis=-1)
    if w == 2:
        assert np.all(reply + reply[:, ::-1, ::-1] == 1)
        assert np.all(ref['truth'] + ref['truth'][:, ::-1, ::-1] == 1)
        np.testing.assert_array_equal(selected, selected[:, ::-1, ::-1, :, ::-1])
    return dict(keep=raw['keep'], seed=raw['seed'], reply=reply, decisions=selected, **ref)


def metric(e):
    """Rows × methods × honest/inverted. Units are expected errors, not new draws."""
    n = len(e)
    result = {}
    for j, name in enumerate(METHODS):
        loss = e[:, j]
        right, wrong = map(int, loss.sum(0))
        unit = 19 * right + wrong
        result[name] = dict(honest=right, inverted=wrong, units20=unit,
                            changed=int(np.count_nonzero(loss[:, 0] != loss[:, 1])),
                            error_percent=[((100 - q) * right + q * wrong) / n for q in PERCENT])
    return dict(n=n, methods=result)


def evaluate(subset, law, patterns):
    d, ref = subset
    z = ref['decisions']
    y = ref['truth']
    e = (z != y[..., None, None]) | (y[..., None, None] < 0)
    saved = dict(ref, mask=d['mask'], cuts=d['cuts'], available=d['available'],
                 answers=z.reshape(*y.shape, -1))
    report = dict(safety=safety(saved), flips={})
    cardinality = np.array([int(c).bit_count() for c in patterns])
    for k in np.unique(cardinality):
        rows = e[:, cardinality == k].reshape(-1, len(METHODS), 2)
        entry = metric(rows)
        addr = d['address'][:, cardinality == k, :, MAIN]
        entry['addresses'] = np.bincount(addr.ravel(), minlength=4).tolist()
        report['flips'][str(k)] = entry
    if law in 'TQ':
        # Each decision has an opposite truth with exactly the opposite read.
        two = e[:, cardinality == 2]
        assert np.all(two.sum((1, 2, 4)) == 12)
        hist = {}
        for j, name in enumerate(METHODS):
            honest_errors = two[:, :, :, j, 0]
            # Pair A(m) and B(15-m) exactly once per m.
            count = honest_errors[:, :, 0].astype(int) + honest_errors[:, ::-1, 1]
            good, stable, bad = map(int, np.bincount(count.ravel(), minlength=3))
            record = report['flips']['2']['methods'][name]
            assert 2*(good + bad) == record['changed']
            assert record['honest'] == stable + 2*bad
            hist[name] = dict(both_correct=good, unresponsive=stable, both_wrong=bad)
        report['pairs'] = hist
    return report, e


def contrast(stack):
    """Only on balanced complementary pairs is the noise attenuation common."""
    t = stack[..., MAIN, :]
    assert np.all(stack.sum((2, 4)) == stack.shape[2])
    result = {}
    for i, label in enumerate(TESTS):
        b = stack[..., METHODS.index(label), :]
        x = paired(b[..., 0], t[..., 0], 15200 + i)
        h1, h0 = int((b[..., 1] & ~t[..., 1]).sum()), int((~b[..., 1] & t[..., 1]).sum())
        x['corrected20'] = 19*x['helped'] + h1
        x['added20'] = 19*x['harmed'] + h0
        assert x['corrected20'] - x['added20'] == 18*x['net']
        x['honest_net'] = x['net']
        x['delta_points'] *= .9
        x['ci_points'] = [.9*c for c in x['ci_points']]
        x['passed'] = x['net'] > 0 and 200*int(x['tail']) < (1 << x['nonzero_groups'])
        for key in ('below_one_percent', 'reference', 'learned', 'helped', 'harmed', 'net'):
            del x[key]
        result[label] = x
    return result


def guard(e):
    a, b = e[:, MAIN], e[:, BASE]
    assert np.all(b[:, 0] == b[:, 1])
    def units(x):
        return int(x.sum(0) @ np.array([19, 1]))
    delta = units(a) - units(b)
    return dict(n=len(a), base20=units(b), target20=units(a),
                corrected20=units(~a & b), added20=units(a & ~b),
                extra_points=5*delta/len(a), passed=delta * 50 <= len(a))


def aggregate(errors, spec):
    def pool(group, flips):
        out = []
        for k in group:
            use = [int(c).bit_count() in flips for c in spec[k + '_patterns']]
            a = errors[k][:, use]
            out.append(a.reshape(len(a), -1, len(METHODS), 2))
        return out
    single = np.stack(pool('TQ', (2,)))
    tests = contrast(single)
    checks = {g + '_' + ''.join(map(str, ks)):
              guard(np.concatenate([x.reshape(-1, len(METHODS), 2) for x in pool(g, ks)]))
              for g, ks in CHECKS}
    return dict(endpoint=metric(single.reshape(-1, len(METHODS), 2)), contrasts=tests,
                checks=checks, all_ten=all(x['passed'] for x in tests.values()),
                guardrails=all(x['passed'] for x in checks.values()))


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    spec = checked()
    manifest = ROOT / 'bound.json'
    lock = json.loads(manifest.read_bytes())
    assert lock['source'] == FROZEN and lock['methods'] == METHODS and lock['target'] == TARGET
    for name, expected in lock['sha256'].items():
        assert digest(ROOT / name) == expected
    reports, held, full, hashes = {}, {}, {}, {}
    for law in LAWS:
        with np.load(ROOT / (law + '_potential.npz')) as f:
            d = dict(f)
        ref = attach(d, spec, law)
        f = ROOT / (law + '_labels.npz')
        npz(f, **ref)
        hashes[f.name] = digest(f)
        keep = ref['keep']
        assert (keep.reshape(-1, 20).sum(1) == 18).all()
        result, full[law] = evaluate((d, ref), law, spec[law + '_patterns'])
        select = tuple({k: v[keep] for k, v in row.items()} for row in [d, ref])
        selected, held[law] = evaluate(select, law, spec[law + '_patterns'])
        reports[law] = dict(all=result, release=selected)
        print(law, [(k, v['methods'][TARGET]['units20']) for k, v in selected['flips'].items()],
              selected['safety']['passed'], flush=True)
        del d, ref, select
    main_result = aggregate(held, spec)
    whole = np.concatenate([full[law][:, [3, 5, 6, 9, 10, 12]] for law in 'TQ'])
    record = dict(target=TARGET, methods=METHODS, errors_q_percent=PERCENT, bound=digest(manifest),
                  labels=hashes, scores=reports, unfiltered=metric(whole.reshape(-1, len(METHODS), 2)),
                  safety=all(x['release']['safety']['passed'] for x in reports.values()), **main_result)
    save(ROOT / 'results.json', record)
    print('all ten, guardrails, safety', record['all_ten'], record['guardrails'], record['safety'])


if __name__ == '__main__':
    main()
