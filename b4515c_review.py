"""Read-only CPU check of the B45.15c release and paired response decomposition.

Only NumPy and the b45/local tree are needed. Use --json for the post-test
diagnostics. This script makes no new predictions or policy choices.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / 'b45' / 'local'
HASH = '1245f261bad8b40752ba8871835d2598dd130784569125f7d923259c4dccc50d'
METHODS = ['split', 'peak', 'local', 'split_net', 'guard_dp', 'direct', 'anchor',
           'ignore', 'profile', 'root_split', 'median_split', 'root_peak', 'root_anchor',
           'dp32', 'dp28']


def read(name, digest):
    data = (ROOT / name).read_bytes()
    assert sha256(data).hexdigest() == digest, name
    return json.loads(data)


def units(x):
    return int((x @ [19, 1]).sum())


def load(law, design, report, counts):
    with np.load(ROOT / f'{law}_potential.npz') as x, np.load(ROOT / f'{law}_labels.npz') as y:
        use = design[law + '_keep']
        np.testing.assert_array_equal(use, y['keep'])
        np.testing.assert_array_equal(design[law + '_seed'], y['seed'])
        assert (use.reshape(32, 20).sum(1) == 18).all()
        masks = design[law + '_patterns']
        flips = np.array([int(m).bit_count() for m in masks])
        q = x['address'][use]
        readings = x['reading'][use][..., 5:, 8]
        np.testing.assert_array_equal(q, abs(readings).argmax(-1))
        bit = (masks[None, :, None] >> q) % 2
        np.testing.assert_array_equal(y['reply'][use], bit)
        pred = x['potential'][use]
        assert np.isin(pred, (0, 1)).all()
        np.testing.assert_array_equal(pred[..., :13, :], x['routes'][use] % 2)
        a = np.where(bit[..., None, None] == 0, pred, pred[..., ::-1])
        np.testing.assert_array_equal(a, y['decisions'][use])
        truth = y['truth'][use]
        assert np.isin(truth, (0, 1)).all()
        e = a != truth[..., None, None]
        if law in 'TQ':
            np.testing.assert_array_equal(pred, pred[:, ::-1, ::-1])
            np.testing.assert_array_equal(q, q[:, ::-1, ::-1])
            assert (bit + bit[:, ::-1, ::-1] == 1).all()
            assert (truth + truth[:, ::-1, ::-1] == 1).all()
            assert (e[:, flips == 2].sum((1, 2, 4)) == 12).all()
        valid = (x['cuts'][use] % 4) == 0
        ref = y['true_paths'][use]
        assert ref.any(-1).all() and not (ref & ~valid).any()
        assert x['available'][use].all() and not y['bad_input'][use].any()
        exit_mask = valid[..., ::2].any(-1).astype(int) + 2*valid[..., 1::2].any(-1)
        np.testing.assert_array_equal(exit_mask, x['mask'][use])
        assert ((exit_mask & (1 << truth)) > 0).all()
        counts += [truth.size, (exit_mask != 3).sum(), (exit_mask == 3).sum(), ref.sum()]
        for k in np.unique(flips):
            block = report['scores'][law]['release']['flips'][str(k)]
            errors = e[:, flips == k].reshape(-1, len(METHODS), 2)
            assert block['n'] == len(errors)
            for j, name in enumerate(METHODS):
                v = block['methods'][name]
                assert list(errors[:, j].sum(0)) == [v['honest'], v['inverted']]
                assert units(errors[:, j]) == v['units20']
        active = np.ptp(np.sign(readings), axis=-1) != 0
        separation = x['signs'][use].prod(-1) == -1
        grouping = np.where(~active, 0, np.where(separation, 1, 2))
        assert np.array_equal(a[~active][:, 0], a[~active][:, METHODS.index('ignore')])
        assert np.array_equal(a[~separation][:, 0], a[~separation][:, METHODS.index('guard_dp')])
        assert np.array_equal(a[separation][:, 0], a[separation][:, METHODS.index('local')])
        return e, grouping, flips


def pool(bank, key):
    laws, ks = key.split('_')
    groups, types = [], []
    for law in laws:
        e, tags, flips = bank[law]
        choose = np.isin(flips, [int(k) for k in ks])
        groups.append(e[:, choose].reshape(len(e), -1, len(METHODS), 2))
        types.append(tags[:, choose].reshape(len(e), -1))
    return np.concatenate(groups), np.concatenate(types)


def bootstrap(record, bank):
    for i, (pair, result) in enumerate(record['comparisons'].items()):
        key, name = pair.split('/')
        blocks = pool(bank, key)[0]
        advantage = blocks[:, :, METHODS.index(name)].astype(int) - blocks[:, :, 0]
        d = advantage.sum(1) @ [19, 1]
        assert result['corrected20'] == units(advantage > 0)
        assert result['added20'] == units(advantage < 0)
        rng = np.random.default_rng([451531, i])
        resampled = np.zeros(20000)
        for stratum in d.reshape(-1, 576):
            values, counts = np.unique(stratum, return_counts=True)
            draw = rng.multinomial(576, counts/576, size=len(resampled))
            resampled += (draw * values).sum(1)
        bounds = np.quantile(5*resampled/result['n'], [.025, .975])
        np.testing.assert_allclose(bounds, result['ci_points'], atol=1e-12, rtol=0)


def decompose(x, baseline):
    """Post hoc identity mistakes per response and finite-sample affine difference."""
    v = x.reshape(-1, len(METHODS), 2)
    candidate = v[:, 0]
    other = v[:, METHODS.index(baseline)]
    harm = (candidate & ~other).sum(0).tolist()
    help_ = (~candidate & other).sum(0).tolist()
    a, b = [h - g for h, g in zip(harm, help_)]
    slope = b - a
    crossing = Fraction(-a, slope) if slope else None
    inside = str(crossing) if crossing is not None and 0 <= crossing <= Fraction(1, 2) else None
    return dict(n=len(v), harms=harm, corrections=help_, excess_at_zero=a, slope=slope,
                excess20=19*a+b, crossing_in_half=inside,
                split_never_better=sum(help_) == 0, split_never_worse=sum(harm) == 0)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    r = read('results.json', HASH)
    lock = read('bound.json', r['bound'])
    assert METHODS == lock['methods'] == r['methods']
    files = {**lock['sha256'], **r['labels']}
    assert len(files) == 51
    for name, expected in files.items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    counts = np.zeros(4, dtype=int)
    with np.load(ROOT / 'design.npz') as design:
        bank = {law: load(law, design, r, counts) for law in 'TQRJL'}
    bootstrap(r, bank)
    rows = {}
    for key in ('J_01', 'TQ_2', 'L_1'):
        block, group = pool(bank, key)
        error = {}
        for j, method in enumerate(METHODS):
            u = units(block[:, :, j])
            if key in r['endpoints']:
                assert u == r['endpoints'][key]['methods'][method]['units20']
            error[method] = u
        parts = {}
        for method in ('peak', 'local', 'split_net', 'guard_dp', 'anchor'):
            parts[method] = {'all': decompose(block, method)}
            for tag, name in enumerate(('inactive', 'active_split', 'active_other')):
                parts[method][name] = decompose(block[group == tag], method)
            assert parts[method]['all']['excess20'] == error['split'] - error[method]
            assert sum(v['excess20'] for k, v in parts[method].items() if k != 'all') == error['split'] - error[method]
        rows[key] = dict(n=group.size, units20=error, comparisons=parts)
    if args.json:
        print(json.dumps(dict(source=HASH, scope='Post-test audit of fixed responses. No new policy.',
                              order=['honest', 'inverted'], rows=rows), indent=2))
        return
    print('Verified 51 archives and ten bootstrap intervals')
    print('Released packets, unique, ambiguous and compatible paths:', *counts)
    for name, table in rows.items():
        print(name, table['n'], 'decisions, expected wrong at 5%')
        print('  ' + ', '.join(f'{k} {v/20:g}' for k, v in table['units20'].items()))
        for k, v in table['comparisons'].items():
            m = v['all']
            print(f"  split minus {k}: {m['excess_at_zero']:+d} {m['slope']:+d}*q")


if __name__ == '__main__':
    main()
