"""B45.19a. Verify the lock before joining frozen predictions to correspondences."""
import argparse
import csv
from hashlib import sha256
import io
from itertools import product
import math
from unittest.mock import patch
import numpy as np

from b4518_core import dump, load, save, same
import b4518d_score as dual
from b4518d_eyes import READERS
from b4519_design import CLOCKS, HERE, LAWS, SHAPE, paths, verify

CASE = np.indices(SHAPE, dtype='i4').reshape(7, -1)
PANEL = {'All':(0, 1), 'S':(0,), 'A':(1,)}
METRICS = ('wrong', 'high_wrong', 'cost')
J = READERS.index('J')


def table(name, rows):
    buffer = io.StringIO()
    w = csv.DictWriter(buffer, rows[0], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    b = buffer.getvalue().encode('utf8')
    p = HERE/name
    if not p.exists():
        with p.open('xb') as f:
            f.write(b)
    assert p.read_bytes() == b


def pick(link, flip, i, rig, mode, event, w, slots):
    frames = []
    for ordinal, tick in enumerate(slots[5:]):
        bad = np.array([5, 6, 8, 9])[event % 4] == tick
        source = np.where(bad, 1-w+2*(event//4), w)
        back = ((mode != 0) & (flip[i] == ordinal+1)).astype(int)
        frames.append(link[i, rig, back, source, tick-5])
    return np.column_stack(frames)


def by_action(v, action):
    return v[np.arange(len(action)), action]


def score_law(raw, out):
    i, r, m, arm, l, h, w = CASE
    n = len(i)
    plane = dual.symbols(raw)
    with patch.object(dual, 'feed', pick):
        a, b = [dual.screen(raw, out, CASE, k, plane) for k in range(2)]
    same(a[0], b[0])
    same(a[4], b[4])
    truth = a[0]
    guard = {k:np.stack([a[2][k], b[2][k]], 1) for k in a[2]}
    choice = out['choice']
    assert choice.shape == (n, 12) and np.isin(choice, [0, 1]).all()
    assert not choice[:, 0].any() and choice[:, 1].all()
    items = {k:np.stack([a[1][k], b[1][k]], 1) for k in
             ('loss', 'accurate', 'inaccurate', 'fallback', 'fallback20', 'dual', 'failed',
              'fused_excluded', 'protected_excluded', 'left', 'right', 'hits', 'query_true')}
    # Score ordinary errors after protection. High is ALWAYS based on the
    # original uncalibrated preference, even if protection changes a choice.
    wrong = items['loss'][:, :, J]
    assert np.isin(wrong, (0, 20)).all()
    err = wrong//20
    raw_error = out['raw'][:, :, J, 0] != truth[:, None]
    high = np.abs(out['margins'][:, :, 2]) >= np.log(19.)
    items.update(high=high, high_wrong=high*err, raw_wrong=raw_error,
                 raw_high_wrong=high & raw_error, changed=err != raw_error,
                 cost=err*(1+high), n=np.ones_like(err))
    packs = []
    for c in choice.T:
        here = {k:dual.group_sum(by_action(v, c), CASE) for k, v in items.items()}
        here['late'] = dual.group_sum(c, CASE)
        here['different_I'] = dual.group_sum(c != choice[:, -1], CASE)
        packs.append(here)
    group = {k:np.stack([x[k] for x in packs], 3) for k in packs[0]}
    same(group['loss'][..., J], 20*(group['cost']-group['high_wrong']))
    same(group['loss'], 19*group['accurate']+group['inaccurate'])
    return group, guard, dict(truth=truth, cost=np.stack([err, high*err, err*(1+high)], -1),
                              status=items['query_true'])


def subtotal(cell, v, count):
    a = np.zeros((count, *v.shape[1:]), 'i4')
    np.add.at(a, cell, v.astype('i4'))
    return a


def partition(key, check):
    _, ref, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    for v in check:
        same(v[ref][inv], v)
    return ref, inv


def prefix_min(key, loss, groups, branch, action):
    """Buy one of b and d for every member of an observed prefix class."""
    def summary(ids, v):
        return subtotal(groups[ids], v, 80).reshape(40, 2, *v.shape[1:])

    ref, inv = partition(key, (action,))
    totals = subtotal(inv, loss, len(ref))
    counts = np.bincount(inv)
    cross = np.bincount(inv, weights=branch)
    mixed = (cross > 0) & (cross < counts)
    cond, idx = partition(np.column_stack([key, branch]), (action,))
    with_law = subtotal(idx, loss, len(cond)).min(1)
    lower = summary(ref, totals.min(1))
    informed = summary(cond, with_law)
    assert (lower >= informed).all()
    return dict(prefix_floor=lower, known_branch_floor=informed,
                prefixes=summary(ref, np.ones(len(ref))), joint_prefix=summary(ref, mixed),
                joint_rows=summary(ref, counts*mixed))


def pairs(first, second):
    """Within one imaging condition, pool F and D/C. Re-intern actual pixel
    tuples in a shared book. No key may reveal branch, world, S/A or fault time.
    """
    raw, out, extra = zip(first, second, strict=True)
    for name in ('white', 'entry', 'hom', 'width', 'polarity', 'flip', 'seed'):
        same(raw[0][name], raw[1][name])
    combined = {k:np.concatenate([a[k] for a in raw]) for k in ('index', 'pixels', 'counts')}
    bank = np.split(dual.symbols(combined), [len(raw[0]['counts'])])
    histories = np.concatenate([planes[o['key'][o['lookup']], np.arange(2)]
                                for planes, o in zip(bank, out, strict=True)], 1)
    same(histories[0, :, 0], histories[1, :, 0])
    n = histories.shape[1]
    branch = np.repeat([0, 1], n//2)
    i, r, mode, arm = np.tile(CASE[:4], (1, 2))
    group = 2*i+arm
    context = np.column_stack([group, r, mode])
    key = np.column_stack([context, histories[0, :, 0]])
    choice, pred, addr, mask = (np.concatenate([a[k] for a in out])
                                 for k in ('choice', 'policies', 'address', 'mask'))
    y, costs, status = (np.concatenate([e[k] for e in extra]) for k in ('truth', 'cost', 'status'))
    # Even mechanism and execution flags are hidden from the timing agent.
    partition(np.column_stack([i, r, histories[0, :, 0]]), (choice,))
    bounds = prefix_min(key, costs, group, branch, choice)
    rows = []
    for c in choice.T:
        view = histories[c, np.arange(n)].reshape(n, -1)
        value = by_action(costs, c)
        history = np.column_stack([context, c, view])
        ref, inv = partition(history, tuple(by_action(v, c) for v in (addr, status, mask, pred)))
        size = len(ref)
        hist = np.bincount(2*inv+y, minlength=2*size).reshape(size, 2)
        smaller = hist.min(1)
        total = hist.sum(1)
        mixed = smaller > 0
        ties = smaller*2 == total
        def add(v):
            return subtotal(group[ref], v, 80).reshape(40, 2)
        d = dict(lower=add(smaller), ambiguous=add(total*mixed), tied=add(total*ties),
                 histories=add(np.ones(size)), conflicts=add(mixed))
        for k, sign in [('tie', ties), ('skew', mixed & ~ties), ('pure', ~mixed)]:
            v = subtotal(group, value*sign[inv, None], 80).reshape(40, 2, 3)
            d[k] = v
        achievable = d['tie']+d['skew']+d['pure']
        same(2*d['tie'][..., 0], d['tied'])
        assert (achievable[..., 0] >= d['lower']).all()
        assert (achievable >= bounds['prefix_floor']).all()
        rows.append(d)
    bounds.update({k:np.stack([d[k] for d in rows], 2) for k in rows[0]})
    return bounds


def collect(lock):
    verify(lock)
    design = load(HERE/'design.npz')
    blocks, checks = [], []
    for j in range(5):
        section = slice(40*j, 40*j+40)
        data, by_trial, failures = [], [[], []], []
        for suffix in ('', 'T'):
            law_records = []
            for tag in 'FDC':
                law = tag+suffix
                raw, out = map(load, paths(law, j))
                for k in design:
                    same(raw[k], design[k][section])
                group, guard, extra = score_law(raw, out)
                data.append(group)
                law_records.append((raw, out, extra))
                failures.append(guard['failed'].reshape(40, -1).any(1))
                for subset, take in [('all', np.ones(40, bool)), ('released', raw['keep'])]:
                    mark = take[CASE[0]]
                    counts = {k:int(v[mark].sum()) for k, v in guard.items() if k != 'max_error'}
                    checks.append(dict(shard=j, law=law, subset=subset, packets=2*int(mark.sum()),
                                       max_error=float(guard['max_error'][mark].max()), **counts))
            for z in range(2):
                by_trial[z].append(pairs(law_records[0], law_records[1+z]))
        pack = {k:np.stack([row[k] for row in data], 1) for k in data[0]}
        for k in by_trial[0][0]:
            pack[k] = np.stack([arm[0][k]+arm[1][k] for arm in by_trial], 1)
        pack['failure'] = np.any(failures, 0)
        blocks.append(pack)
        print('RISK_SCORE', j, flush=True)
    return dict(**design, **{k:np.concatenate([g[k] for g in blocks]) for k in blocks[0]}), checks


def extract(data, regime, arm, panel, clock):
    z = 'DC'.index(regime)
    a = 'XY'.index(arm)
    c = CLOCKS.index(clock)
    laws = (0, z+1, 3, z+4)
    names = ['n', 'late', 'different_I', 'loss', 'accurate', 'inaccurate', 'fallback', 'fallback20',
             'dual', 'failed', 'fused_excluded', 'protected_excluded', 'left', 'right', 'hits',
             'query_true', 'high', 'high_wrong', 'raw_wrong', 'raw_high_wrong', 'changed', 'cost']
    def sums(k):
        return sum(data[k][data['keep'], t, a, p, c].astype('i8') for t in laws for p in PANEL[panel])
    v = {k:sums(k) for k in names}
    v['wrong'] = v['loss'][:, J]//20
    same(v['wrong']+v['high_wrong'], v['cost'])
    if panel == 'All':
        for k in ('lower', 'ambiguous', 'tied', 'histories', 'conflicts', 'tie', 'skew', 'pure'):
            v[k] = data[k][data['keep'], z, a, c]
        for k in ('prefix_floor', 'known_branch_floor', 'joint_prefix', 'joint_rows', 'prefixes'):
            v[k] = data[k][data['keep'], z, a]
        assert (v['loss'] >= 20*v['lower'][:, None]).all()
        same(v['tie']+v['skew']+v['pure'], np.column_stack([v[k] for k in METRICS]))
    return v


def summarize(data):
    rows, risk, limits = [], [], []
    for rg, arm, panel, clock in product('DC', 'XY', PANEL, CLOCKS):
        vals = extract(data, rg, arm, panel, clock)
        v = {k:b.sum(0) for k, b in vals.items()}
        n = int(v['n'])
        assert n == {'All':92160, 'S':23040, 'A':69120}[panel]
        base = dict(trial=rg+arm, panel=panel, clock=clock, n=n)
        for h, reader in enumerate(READERS):
            loss = int(v['loss'][h])
            assert loss == 19*v['accurate'][h]+v['inaccurate'][h]
            rows.append(dict(**base, reader=reader, expected20=loss, error_pct=5*loss/n,
                             correct_report=int(v['accurate'][h]), bad_report=int(v['inaccurate'][h]),
                             fallback20=int(v['fallback20'][h]),
                             **{k:int(v[k]) for k in ('late', 'different_I', 'left', 'right', 'hits',
                                'query_true', 'dual', 'fallback', 'fused_excluded',
                                'protected_excluded', 'failed')}))
        risk.append(dict(**base, reader='J', **{k:int(v[k]) for k in
                         ('late', 'different_I', 'wrong', 'high', 'high_wrong', 'cost',
                          'raw_wrong', 'raw_high_wrong', 'changed')}))
        if panel == 'All':
            d = {k:int(v[k]) for k in ('lower', 'ambiguous', 'tied', 'histories', 'conflicts',
                                       'prefixes', 'joint_prefix', 'joint_rows')}
            for k in ('prefix_floor', 'known_branch_floor', 'tie', 'skew', 'pure'):
                for m, metric in enumerate(METRICS):
                    d[k+'_'+metric] = int(v[k][m])
            limits.append(dict(**base, **d))
    return rows, risk, limits


def contrasts(data):
    recorded = []
    for rg, arm in product('DC', 'XY'):
        cache = {clock:extract(data, rg, arm, 'All', clock) for clock in CLOCKS}
        refs = [(c, 'J', m) for c in ('Q', 'Phase', 'Z', 'L', 'Full', 'Ord') for m in METRICS]
        refs += [(c, h, 'wrong') for c, heads in [('I', 'GBEH'), ('Phase', 'GB'), ('Q', 'E')]
                 for h in heads]
        for c, h, metric in refs:
            index = len(recorded)
            ctrl = cache[c][metric]*20 if h == 'J' else cache[c]['loss'][:, READERS.index(h)]
            x = ctrl-20*cache['I'][metric]
            assert x.shape == (180,) and np.issubdtype(x.dtype, np.integer)
            rng = np.random.default_rng([451919, index])
            dist = np.sort(np.concatenate([x[rng.integers(0, 180, (500, 180))].sum(1)
                                           for _ in range(40)]))
            a, b = int((x > 0).sum()), int((x < 0).sum())
            count = min(2**(a+b), 2*sum(math.comb(a+b, k) for k in range(min(a, b)+1)))
            lo, net, hi = int(dist[499]), int(x.sum()), int(dist[19499])
            verdict = 'unresolved'
            if count*2000 < 2**(a+b):
                if min(lo, net, a-b) > 0:
                    verdict = 'better'
                if max(hi, net, a-b) < 0:
                    verdict = 'worse'
            recorded.append(dict(index=index, trial=rg+arm, clock='I', reader='J', metric=metric,
                                 reference=c, against=h, wins=a, losses=b, ties=180-a-b,
                                 net20=net, lower20=lo, upper20=hi, denominator20=1843200,
                                 gain_pp=net*5/92160, lower_pp=lo*5/92160, upper_pp=hi*5/92160,
                                 p=count/(2**(a+b)), verdict=verdict,
                                 paired=sha256(x.astype('<i4').tobytes()).hexdigest(),
                                 draws=sha256(dist.astype('<i4').tobytes()).hexdigest()))
    assert len(recorded) == 100
    return recorded


def main(lock):
    data, checks = collect(lock)
    p = HERE/'groups.npz'
    if not p.exists():
        save(p, **data)
    recorded = load(p)
    assert set(recorded) == set(data)
    for k in data:
        same(recorded[k], data[k])
    rows, risk, limits = summarize(data)
    tests = contrasts(data)
    for name, items in [('results', rows), ('risk', risk), ('limits', limits),
                        ('contrasts', tests), ('safety', checks)]:
        table(name+'.csv', items)
    info = dict(lock=lock, clocks=CLOCKS, readers=READERS, laws=LAWS, arms='XY', panels='SA')
    for name in ('all', 'released'):
        subset = [row for row in checks if row['subset'] == name]
        select = data['keep'] if name == 'released' else np.ones(200, bool)
        n = int(select.sum())
        count = int(data['failure'][select].sum())
        total = {k:sum(row[k] for row in subset) for k in
                 ('packets', 'invalid', 'alarm', 'excluded', 'outside', 'failed', 'paths', 'erased')}
        assert total['packets'] == 3072*n
        assert (count > 0) == (total['failed'] > 0)
        info[name] = dict(groups=n, failing_groups=count, max_error=max(row['max_error'] for row in subset),
                          upper95_if_zero=None if count else 1-.05**(1/n), **total)
    primary = [x for x in tests if x['trial'] == 'CY' and x['reference'] in ('Q', 'Phase')
               and x['against'] == 'J' and x['metric'] in ('wrong', 'high_wrong')]
    assert len(primary) == 4
    info['principal_checks'] = {x['reference']+'_'+x['metric']:x['verdict'] for x in primary}
    info['success'] = info['all']['failed'] == 0 and all(x['verdict'] == 'better' for x in primary)
    dump(HERE/'summary.json', info)
    print('RISK_RELEASED', info['released'])
    print('RISK_PRIMARY', info['principal_checks'], info['success'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
