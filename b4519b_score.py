"""Score B45.19b only after an independently published lock. Keep all 38 contrasts."""
import argparse
from hashlib import sha256
from itertools import product
from math import comb
from unittest.mock import patch
import numpy as np

import b4518d_score as old
from b4518_core import load, dump, save, same
from b4519_score import pick
from b4519b_design import HERE, LAWS, SHARDS, HEADS, CASE, ROWS, paths, verify

CLOCKS = ['014', '034', 'I']
PANEL = {'All':[0, 1], 'S':[0], 'A':[1]}
HIGH = ['J', 'Plain', 'Rnet']
KINDS = ['BothCorrect', 'CorrectWrong', 'WrongCorrect', 'BothWrong']


def table(name, records):
    with patch.object(old, 'HERE', HERE):
        old.table(name+'.csv', records)


def pairsums(y, z, case):
    """Joint errors with identical reply noise but each sample's own query address."""
    assert y.shape == z.shape == (case.shape[1], len(HEADS), 2)
    code = y.astype('i1')*2+z
    return np.stack([old.group_sum(19*(code[..., 0] == t)+(code[..., 1] == t), case)
                     for t in range(4)], -1)


def symbols(raw, cache, out):
    # Zoom in on exact single-eye pixels using sparse, nonzero, sorted representations.
    edges = np.r_[0, raw['counts'].ravel().cumsum(dtype='i8')]
    keys = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        key = (raw['index'][a:b].tobytes(), raw['pixels'][a:b].tobytes())
        keys.append(cache.setdefault(key, len(cache)))
    source = out['key'][out['lookup'][1]]
    return np.array(keys).reshape(-1, 2)[source, [0, 1]]


def gates(raw, out, law, cache):
    i, r, mode, arm, left, right, w = CASE
    plane = old.symbols(raw)
    with patch.object(old, 'feed', pick):
        reports = [old.screen(raw, out, CASE, k, plane) for k in (0, 1)]
    y = reports[0][0]
    same(y, reports[1][0])
    guard = {k:np.stack([a[2][k] for a in reports], 1) for k in reports[0][2]}
    extra = out['extra']
    assert np.isin(extra, [0, 1]).all()
    assert ((out['mask'][:, :, None] & (1 << extra)) != 0).all()
    pred = np.concatenate([out['policies'], np.repeat(extra[..., None], 2, axis=3)], 2)
    assert pred.shape == (10240, 2, 16, 2)
    assert np.isin(pred, [0, 1]).all()
    status = (mode[:, None] == 1) & (raw['flip'][i, None] == 1+out['address'])
    err = pred != y[:, None, None, None]
    error = np.where(status[..., None, None], err[..., ::-1], err)
    loss = 19*error[..., 0]+error[..., 1]
    for k in (0, 1):
        same(loss[:, k, :8], reports[k][1]['loss'])
    margins = np.concatenate([out['margins'][:, :, 2:3], out['values'][:, :, [2, 5]]], 2)
    high = abs(margins) >= np.log(19.)
    hw = high*(loss[..., [4, 12, 15]] == 20)
    per = dict(loss=loss, high=high, high_wrong=hw,
               routing=out['stages'] != (law[0] != 'F'),
               fallback=~np.isin(out['native'], [1, 2, 3]), dual=out['mask'] == 3)
    selected = out['choice'][:, [0, 1, -1]]
    same(selected[:, :2], np.tile([0, 1], (len(i), 1)))
    assert np.isin(selected, [0, 1]).all()
    data = {k:old.group_sum(v[ROWS[:, None], selected], CASE) for k, v in per.items()}
    data['n'] = old.group_sum(np.ones_like(selected), CASE)
    data['late'] = old.group_sum(selected, CASE)
    return data, guard, (symbols(raw, cache, out), y, error[:, 1])


def pair_check(one, other=None):
    x, y, e = one
    if other is None:
        same(x[::2, 1:], x[1::2, 1:])
        assert (x[::2, 0] != x[1::2, 0]).any(1).all()
        same(y[::2], 1-y[1::2])
        return pairsums(e[::2], e[1::2], CASE[:, ::2])
    b, v, g = other
    same(x[:, 1:], b[:, 1:])
    assert (x[:, 0] != b[:, 0]).any(1).all()
    same(y, v)
    return pairsums(e, g, CASE)


def summarize(guard, use):
    obj = {key:int(v[use].sum()) for key, v in guard.items() if key != 'max_error'}
    obj['packets'] = int(guard['failed'][use].size)
    obj['max_error'] = float(guard['max_error'][use].max())
    return obj


def collect(members):
    pieces, joined, failures, safety = [], [], [], []
    for j in range(SHARDS):
        part = slice(j*40, (j+1)*40)
        chunks, twins, issues = [], [], []
        for suffix in ('', 'T'):
            cache, comparisons, common = {}, [], {}
            for key in 'FLR':
                law = key+suffix
                raw, out = (load(p) for p in paths(law, j))
                for col, v in members.items():
                    same(raw[col], v[part])
                for col in ['white', 'entry', 'width', 'polarity', 'hom', 'parameters', 'flip']:
                    same(raw[col], common.setdefault(col, raw[col]))
                data, guard, pair = gates(raw, out, law, cache)
                chunks.append(data)
                comparisons.append(pair)
                issues.append(guard['failed'].reshape(40, -1).any(1))
                for label in ('all', 'released'):
                    use = np.ones(len(ROWS), bool) if label == 'all' else raw['keep'][CASE[0]]
                    safety.append(dict(shard=j, law=law, subset=label, **summarize(guard, use)))
            twins.append(np.stack([pair_check(comparisons[1], comparisons[2]),
                                    pair_check(comparisons[0])], 1))
        joined.append(np.stack(twins, 1))
        pieces.append({k:np.stack([v[k] for v in chunks], 1) for k in chunks[0]})
        failures.append(np.logical_or.reduce(issues))
        print('ROLE_COUNTS', j, flush=True)
    group = {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    group.update(**members, pair=np.concatenate(joined), failure=np.concatenate(failures))
    assert group['loss'].shape == (120, 6, 2, 2, 3, 16)
    assert group['pair'].shape == (120, 2, 2, 2, 2, 16, 4)
    return group, safety


def arm_counts(g, name, a, panel='All', law='All', clock=2):
    x = g[name][g['keep']][:, :, a, :, clock]
    mask = [k for k, label in enumerate(LAWS) if label[0] == law or law == 'All']
    return x[:, mask][:, :, PANEL[panel]].sum((1, 2), dtype='i8')


def paired(g, task, a, panel='All'):
    x = g['pair'][g['keep']][:, :, task, a]
    return x[:, :, PANEL[panel]].sum((1, 2), dtype='i8')


def contrast(index, name, metric, baseline, v, n):
    """v in twentieths per released group, positive supports Rnet."""
    assert v.shape == (108,) and np.issubdtype(v.dtype, np.integer)
    wins, losses = int((v > 0).sum()), int((v < 0).sum())
    eff = wins+losses
    p = min(1., 2*sum(comb(eff, j) for j in range(min(wins, losses)+1))/2**eff)
    rng = np.random.default_rng([451920, index])
    counts = v[rng.integers(0, 108, (20000, 108))].sum(1)
    lo, hi = np.sort(counts)[[499, 19499]]
    net = int(v.sum())
    ok = p < .05/38
    verdict = 'unresolved'
    if ok and wins > losses and net > 0 and lo > 0:
        verdict = 'better'
    if ok and wins < losses and net < 0 and hi < 0:
        verdict = 'worse'
    return dict(index=index, arm=name, metric=metric, baseline=baseline, n=n,
                wins=wins, losses=losses, ties=108-eff, net20=net,
                lower20=int(lo), upper20=int(hi), gain_pp=5*net/n, lower_pp=5*lo/n,
                upper_pp=5*hi/n, p=p, verdict=verdict,
                paired=sha256(v.astype('<i8').tobytes()).hexdigest())


def report(g, safety, lock):
    rows, pairs, tests = [], [], []
    for a, name in enumerate('XY'):
        for panel, law, k in product(PANEL, ['All', 'F', 'L', 'R'], range(3)):
            values = {field:arm_counts(g, field, a, panel, law, k).sum(0)
                      for field in ('loss', 'high', 'high_wrong', 'n', 'dual', 'routing',
                                    'fallback', 'late')}
            n = int(values['n'])
            if panel == law == 'All':
                assert n == 82944
            for h, head in enumerate(HEADS):
                count = int(values['loss'][h])
                hi = int(values['high'][HIGH.index(head)]) if head in HIGH else ''
                hw = int(values['high_wrong'][HIGH.index(head)]) if head in HIGH else ''
                stage = (int(values['routing'][int(head == 'V')]) if head in
                         ('Rnet', 'V', 'Vote', 'Plain', 'Drop') else '')
                rows.append(dict(arm=name, panel=panel, motion=law, clock=CLOCKS[k], reader=head,
                                 n=n, wrong20=count, error_pct=5*count/n, high=hi,
                                 high_wrong=hw, stage_error=stage, late=values['late'],
                                 dual=values['dual'], gb_fallback=values['fallback']))
        for panel, task in product(PANEL, range(2)):
            summary = paired(g, task, a, panel).sum(0)
            n = summary[0].sum()//20
            assert (summary.sum(1) == n*20).all()
            if panel == 'All':
                assert n == (27648, 13824)[task]
            for row, head in zip(summary, HEADS, strict=True):
                flips = row[1]+row[2] if task == 0 else row[0]+row[3]
                pairs.append(dict(arm=name, panel=panel, pair=['LR', 'F'][task],
                                  reader=head, n=n, flips20=flips,
                                  **{key+'20':v for key, v in zip(KINDS, row, strict=True)}))
        losses = arm_counts(g, 'loss', a)
        for h in range(15):
            tests.append(contrast(len(tests), name, 'wrong', HEADS[h], losses[:, h]-losses[:, -1], 82944))
        high = arm_counts(g, 'high_wrong', a)
        tests.append(contrast(len(tests), name, 'high_wrong', 'J', 20*(high[:, 0]-high[:, -1]), 82944))
        changes = paired(g, 0, a)[:, :, 1:3].sum(2)
        tests.append(contrast(len(tests), name, 'LR_flip', 'J', changes[:, 4]-changes[:, -1], 27648))
        both = paired(g, 1, a)[:, :, 0]
        for h in [4, 14]:
            tests.append(contrast(len(tests), name, 'F_both_right', HEADS[h], both[:, -1]-both[:, h], 13824))
    assert len(tests) == 38 and len(rows) == 1152 and len(pairs) == 192
    checks = {str(t['index']):t['verdict'] for t in tests if t['index'] in [23, 34, 35, 37]}
    signs = tests[36]['net20'] >= 0
    success = all(s == 'better' for s in checks.values()) and signs and not g['failure'].any()
    record = dict(lock=lock, readers=HEADS, high=HIGH, laws=LAWS, clocks=CLOCKS, cells=KINDS,
                  primary=checks, F_count_at_least_J=signs, success=bool(success))
    for label in ('all', 'released'):
        use = g['keep'] if label == 'released' else np.ones(120, bool)
        n = int(use.sum())
        m = [row for row in safety if row['subset'] == label]
        fail = int(g['failure'][use].sum())
        record[label] = dict(groups=n, group_failure=fail, max_error=max(r['max_error'] for r in m),
                             upper95_if_zero=1-.05**(1/n) if fail == 0 else None,
                             **{k:sum(r[k] for r in m) for k in
                                ('failed', 'alarm', 'outside', 'paths', 'erased', 'invalid',
                                 'excluded', 'packets')})
    table('safety', safety)
    table('results', rows)
    table('pairs', pairs)
    table('contrasts', tests)
    dump(HERE/'summary.json', record)
    print('ROLE_VERDICT', checks, signs, success, flush=True)


def score(lock):
    members = verify(lock)
    g, safety = collect(members)
    path = HERE/'groups.npz'
    if not path.exists():
        save(path, **g)
    previous = load(path)
    assert set(previous) == set(g)
    for k in g:
        same(previous[k], g[k])
    report(g, safety, lock)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    score(ap.parse_args().lock)
