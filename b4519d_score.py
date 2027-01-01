"""B45.19d. Score the public prediction lock and retain unsuccessful comparisons."""
import argparse
from hashlib import sha256
from math import comb
from unittest.mock import patch
import numpy as np

import b4518d_score as groups
import b4519c_score as base
from b4518_core import save, load, dump, same
from b4519d_design import CASE, ROWS, LAWS, HEADS, CLOCKS, HERE, SHARDS, verify, paths

CLOCK = CLOCKS.index('A6')
V = HEADS.index('V')
SETS = ['All', 'Independent', 'Common', 'Original', 'Short', 'First', 'Second',
        'Standard', 'Degraded', 'Same', 'Different', 'OO', 'PP', 'OP', 'PO']
COMPARE = ['G', 'B', 'T2', 'E', 'M6', 'Rnet', 'V', 'M8', 'Fixed', 'Cap', 'Diag', 'Solo',
           'NoRef', 'NoCo', 'Blind']
MEASURES = ['loss', 'inside', 'saved', 'lost', 'response', 'perfect', 'inverted']


def table(name, rows):
    with patch.object(groups, 'HERE', HERE):
        groups.table(name+'.csv', rows)


def join(old, p, out):
    new = out['joint']
    assert np.isin(new, [0, 1]).all() and (out['mask'][..., None, None] & (1 << new)).all()
    same(new[:, :, [0, -2], 0], new[:, :, [0, -2], 1])
    p['pred'] = np.concatenate([p['pred'], new], 2)
    pred = p['pred']
    gate = out['layer'] == 2
    different = (new[:, :, 1:] != pred[:, :, V:V+1]).any((2, 3))
    assert not (different & ~gate).any()
    error = pred != p['y'][:, None, None, None]
    conditional = np.where(p['status'][..., None, None], error[..., ::-1], error)
    def cost(x):
        return 19*x[..., 0]+x[..., 1]
    ref = conditional[:, :, V:V+1]
    loss = cost(conditional)
    per = dict(loss=loss, inside=loss*gate[..., None], saved=cost(ref & ~conditional),
               lost=cost(~ref & conditional), gate=gate, response=pred[..., 0] != pred[..., 1],
               perfect=conditional[..., 0], inverted=conditional[..., 1])
    rows = {key:groups.group_sum(v[ROWS[:, None], p['clock']], CASE) for key, v in per.items()}
    same(old['loss'], rows['loss'][..., :18])
    same(rows['saved']-rows['lost'], rows['loss'][..., V:V+1]-rows['loss'])
    same(rows['loss'], 19*rows['perfect']+rows['inverted'])
    old.update(rows)


def collect(members):
    pieces, failures, safety = [], [], []
    for j in range(SHARDS):
        part = slice(40*j, 40*j+40)
        chunks, flags = [], []
        for law in LAWS:
            src, *files = paths(law, j)
            raw = load(src)
            for k, v in members.items():
                same(raw[k], v[part])
            planes = groups.symbols(raw)
            results, items = [], []
            for b, file in enumerate(files):
                out = load(file)
                data, guard, packets = base.evaluate(raw, out, b, law, planes)
                flags.append(guard['failed'].reshape(40, -1).any(1))
                for subset in ('all', 'released'):
                    use = np.ones(len(ROWS), bool) if subset == 'all' else raw['keep'][CASE[0]]
                    safety.append(dict(shard=j, law=law, block=b, subset=subset,
                                       **base.summarize(guard, use)))
                join(data, packets, out)
                results.append(data)
                items.append(packets)
            chunk = {k:np.concatenate([r[k] for r in results], 1) for k in results[0]}
            chunk['bounds'] = base.collisions(items, law)
            assert (chunk['loss'].sum((1, 2)) >= 20*chunk['bounds'][:, :, 3:4]).all()
            chunks.append(chunk)
            print('JOINT_COUNT', j, law, flush=True)
        pieces.append({k:np.stack([a[k] for a in chunks], 1) for k in chunks[0]})
        failures.append(np.logical_or.reduce(flags))
    g = {k:np.concatenate([a[k] for a in pieces]) for k in pieces[0]}
    g.update(**members, failure=np.concatenate(failures))
    assert g['loss'].shape == (80, 8, 4, 2, 6, 27)
    same(g['gate'], g['layer_n'][..., 2])
    same(g['loss'][..., V:V+1]-g['loss'][..., 19:],
         g['inside'][..., V:V+1]-g['inside'][..., 19:])
    return g, safety


def totals(g, label):
    if label not in SETS:
        raise ValueError('Unknown stratum')
    keep = g['keep'].copy()
    if label in ['Short', 'Original']:
        keep &= g['short'] == (label == 'Short')
    include = np.ones((8, 4, 2), bool)
    for j, name in enumerate(LAWS):
        for category, value in [('Independent', 'C' not in name), ('Common', 'C' in name),
                                ('First', name[0] == 'F'), ('Second', name[0] == 'D'),
                                ('Standard', not name.endswith('T')), ('Degraded', name.endswith('T'))]:
            if category == label:
                include[j] = value
    if label in base.TYPES:
        include[:, np.arange(4) != base.TYPES.index(label)] = False
    if label in ['Same', 'Different']:
        include[:, :, int(label == 'Same')] = False
    return {key:g[key][keep][:, include].sum(1, dtype='i8')
            for key in ['n', 'gate', 'dual', 'fallback', 'late', *MEASURES]}


def contrast(index, method, ref, label, metric, diff, n):
    size = len(diff)
    assert diff.ndim == 1 and size in (36, 72) and diff.dtype.kind == 'i'
    a, b = int((diff > 0).sum()), int((diff < 0).sum())
    p = min(1., 2.*sum(comb(a+b, j) for j in range(min(a, b)+1))/2**(a+b))
    order = np.random.default_rng([451930, index]).integers(0, size, (20000, size))
    low, high = np.sort(diff[order].sum(1))[[499, 19499]]
    net = int(diff.sum())
    verdict = 'unresolved'
    if p < .05/26:
        if a > b and low > 0 and net > 0:
            verdict = 'better'
        if a < b and high < 0 and net < 0:
            verdict = 'worse'
    return dict(index=index, method=method, reference=ref, subset=label, metric=metric,
                groups=size, n=int(n), wins=a, losses=b, ties=size-a-b, p=p,
                net20=net, low20=int(low), high20=int(high), gain_pp=5*net/n,
                low_pp=5*low/n, high_pp=5*high/n, verdict=verdict,
                paired=sha256(diff.astype('<i8').tobytes()).hexdigest())


def comparisons(by):
    tests = []
    def add(name, subset='All', field='loss', swap=False):
        data = by[subset]
        a = HEADS.index(name) if swap else HEADS.index('Joint')
        k = CLOCKS.index('I') if swap else CLOCK
        v = data[field][:, k, HEADS.index(name)]-data[field][:, CLOCK, a]
        tests.append(contrast(len(tests), 'A6-'+HEADS[a], CLOCKS[k]+'-'+name, subset, field,
                              v, data['n'][:, CLOCK].sum()))
    for h in COMPARE:
        add(h)
    for h in ['M6', 'M8', 'Rnet']:
        add(h, field='inside')
    for label in ['Independent', 'Common', 'Original', 'Short']:
        add('V', label)
    for label in ['Independent', 'Common']:
        add('Solo', label)
    for h in ['Joint', 'V']:
        add(h, swap=True)
    assert len(tests) == 26
    return tests


def report(g, safety, lock):
    by = {label:totals(g, label) for label in SETS}
    tests = comparisons(by)
    results, mixture, limits = [], [], []
    for label, data in by.items():
        total = {k:v.sum(0) for k, v in data.items()}
        for t, clock in enumerate(CLOCKS):
            n, gate = int(total['n'][t]), int(total['gate'][t])
            if label == 'All':
                assert n == 294912
            for j, name in enumerate(HEADS):
                row = dict(subset=label, clock=clock, reader=name, n=n, conflicts=gate,
                           wrong20=total['loss'][t, j], conflict20=total['inside'][t, j],
                           saved20=total['saved'][t, j], lost20=total['lost'][t, j],
                           response=total['response'][t, j], correct_bit_wrong=total['perfect'][t, j],
                           flipped_bit_wrong=total['inverted'][t, j], late=total['late'][t],
                           dual=total['dual'][t], fallback=total['fallback'][t])
                results.append(dict(**row, pct=5*row['wrong20']/n,
                                    conflict_pct=5*row['conflict20']/gate if gate else ''))
    for j, name in enumerate(HEADS):
        for q in [1, 2, 3]:
            shares = [q*q, (4-q)**2, q*(4-q), q*(4-q)]
            def weight(key):
                return sum(int(by[a][key][:, CLOCK, j].sum())*s
                           for a, s in zip(base.TYPES, shares, strict=True))
            mixture.append(dict(reader=name, opposite_pct=25*q, n=73728,
                                wrong320=weight('loss'), conflict320=weight('inside'),
                                saved320=weight('saved'), lost320=weight('lost'),
                                pct=weight('loss')/320/73728*100))
    for k, clock in enumerate(CLOCKS):
        for law in ['All', *LAWS]:
            mask = [i for i, t in enumerate(LAWS) if t == law or law == 'All']
            values = g['bounds'][g['keep']][:, mask, k].sum((0, 1))
            limits.append(dict(clock=clock, law=law, n=36864*len(mask),
                               **dict(zip(base.COLUMNS, values, strict=True))))
    def better(j):
        return tests[j]['verdict'] == 'better'
    success = not g['failure'].any() and better(6) and tests[6]['net20'] > 0
    strong = success and all(better(j) for j in [7, 8, 9, 11])
    record = dict(lock=lock, laws=LAWS, heads=HEADS, clocks=CLOCKS, arms=base.TYPES,
                  metrics=MEASURES, layers=['Disagree', 'Single', 'Conflict', 'Other'],
                  bounds=base.COLUMNS, tests=26, passed=success, stronger=strong,
                  reference_benefit=better(12), outside_changes=0)
    for label in ('all', 'released'):
        use = g['keep'] if label == 'released' else np.ones(80, bool)
        n = int(use.sum())
        m = [v for v in safety if v['subset'] == label]
        bad = int(g['failure'][use].sum())
        record[label] = dict(groups=n, group_failure=bad, max_error=max(r['max_error'] for r in m),
                             upper95_if_zero=1-.05**(1/n) if bad == 0 else None,
                             **{k:sum(r[k] for r in m) for k in
                                ('failed', 'alarm', 'outside', 'paths', 'erased', 'invalid',
                                 'excluded', 'packets')})
    for name, rows in [('contrasts', tests), ('results', results), ('safety', safety),
                       ('mixture', mixture), ('bounds', limits)]:
        table(name, rows)
    dump(HERE/'summary.json', record)
    print('JOINT_VERDICT', success, strong, better(12))


def score(lock):
    g, safety = collect(verify(lock))
    dest = HERE/'groups.npz'
    if not dest.exists():
        save(dest, **g)
    stored = load(dest)
    assert set(g) == set(stored)
    for k, v in g.items():
        same(stored[k], v)
    report(g, safety, lock)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    score(ap.parse_args().lock)
