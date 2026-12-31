"""Blind B45.18b-X scoring. Group received bytes with the fault locations hidden."""
import argparse
import csv
import io
import json
import math
from collections import Counter
from hashlib import sha256
from itertools import product
from unittest.mock import patch
import numpy as np

from b4518_core import digest, dump, load, same, save, LAWS
import b4518d_score as dual
from b4518d_eyes import MENU, READERS
from b4518d_stats import samples
from b4518x_design import HERE, SHAPE, CLOCKS, ledger, paths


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
        bad = np.array([5, 6, 8, 9])[event] == tick
        other = np.where(bad, 1-w, w)
        back = ((mode != 0) & (flip[i] == ordinal+1)).astype(int)
        frames.append(link[i, rig, back, other, tick-5])
    return np.column_stack(frames)


def classes(context, received, truth, address, status, policy):
    """Minimum number wrong in each cell for a receiver told the context.

    Group on observed history first. Everything else, including query address
    and the conditional predictions, must be constant within that history.
    """
    _, ref, inv = np.unique(np.column_stack([context, received]), axis=0,
                            return_index=True, return_inverse=True)
    idx = inv.ravel()
    for v in (address, status, policy):
        same(v, v[ref][idx])
    pop = np.bincount(2*idx+truth, minlength=2*len(ref)).reshape(-1, 2)
    unavoidable = pop.min(1)
    mixed = unavoidable > 0
    return ref, unavoidable, mixed, pop.sum(1)*mixed, mixed[idx]


def index_add(ix, v):
    values = np.zeros((80, *v.shape[1:]), 'i4')
    np.add.at(values, ix, v.astype('i4'))
    return values.reshape(40, 2, *v.shape[1:])


def block(raw, out):
    case = np.indices(SHAPE).reshape(7, -1)
    i, r, mode, _, left, right, w = case
    n = len(i)
    panel = (left != right).astype(int)
    g = 2*i+panel
    symbols = dual.symbols(raw)
    # Reuse only the physical and decision audits, changing the camera source.
    with patch.object(dual, 'feed', pick):
        a, b = (dual.screen(raw, out, case, k, symbols) for k in (0, 1))
    same(a[0], b[0])
    same(a[4], b[4])
    truth = a[0]
    guard = {key:np.stack([a[2][key], b[2][key]], 1) for key in a[2]}
    col = np.arange(n)
    choice = out['choice']
    assert choice.shape == (n, 7) and np.isin(choice, [0, 1]).all()
    assert not choice[:, 0].any() and choice[:, 1].all()
    _, first, rev = np.unique(np.column_stack([i, r, mode, a[4]]), axis=0,
                              return_index=True, return_inverse=True)
    same(choice, choice[first][rev.ravel()])
    history = symbols[out['key'][out['lookup']], np.arange(2)]
    results = []
    for c in choice.T:
        observed = np.column_stack([c, history[c, col].reshape(n, -1)])
        address = out['address'][col, c]
        status = (mode != 0) & (raw['flip'][i] == address+1)
        pred = out['policies'][col, c]
        context = np.column_stack([i, r, mode, panel])
        ref, lower, conflict, exposed, shared = classes(context, observed, truth, address, status, pred)
        margins = out['margins'][col, c]
        high = 1/(1+np.exp(-abs(margins))) >= .95
        misses = out['raw'][col, c, 2:5, 0] != truth[:, None]
        twin = (observed[::2] == observed[1::2]).all(1)
        q = {k:index_add(g, np.stack([a[1][k], b[1][k]], 1)[col, c])
             for k in ('loss', 'accurate', 'inaccurate', 'fallback', 'fused_excluded',
                       'protected_excluded', 'dual', 'failed', 'left', 'right')}
        q.update(high=index_add(g, high), high_wrong=index_add(g, high & misses),
                 raw_wrong=index_add(g, misses), high_ambiguous=index_add(g, high & shared[:, None]),
                 high_ambiguous_wrong=index_add(g, high & shared[:, None] & misses))
        q.update(n=index_add(g, np.ones(n)), late=index_add(g, c), twins=index_add(g[::2], twin),
                 lower=index_add(g[ref], lower), ambiguous=index_add(g[ref], exposed),
                 conflicts=index_add(g[ref], conflict), classes=index_add(g[ref], np.ones(len(ref))))
        assert (q['loss'] >= 20*q['lower'][:, :, None]).all()
        assert (q['lower'] >= q['twins']).all()
        results.append(q)
    return {k:np.stack([v[k] for v in results], 2) for k in results[0]}, guard


def collect(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    assert ledger() == json.loads((HERE/'bound.json').read_bytes())
    design = load(HERE/'design.npz')
    checks, strata, blocks = [], [], []
    for j in range(10):
        sl = slice(40*j, 40*j+40)
        take = design['keep'][sl]
        counter = {}
        for law in LAWS:
            raw, out = [load(p) for p in paths(law, j)]
            for key, v in design.items():
                same(raw[key], v[sl])
            result, guard = block(raw, out)
            for key, v in result.items():
                counter[key] = counter.get(key, 0)+v
            # This is per group across both possible slates. No method counts twice.
            counter['failure'] = counter.get('failure', False) | guard['failed'].reshape(40, -1).any(1)
            for name, keep in [('all', np.ones(40, bool)), ('released', take)]:
                flags = np.repeat(keep, 128)
                counts = {k:int(v[flags].sum()) for k, v in guard.items() if k != 'max_error'}
                checks.append(dict(shard=j, law=law, subset=name, packets=2*int(flags.sum()),
                                   max_error=float(guard['max_error'][flags].max()), **counts))
            for p, c in product(range(2), range(len(CLOCKS))):
                v = {k:data[take, p, c].sum(0) for k, data in result.items()}
                strata.append(dict(shard=j, law=law, panel='SA'[p], clock=CLOCKS[c],
                                   n=int(v['n']), twins=int(v['twins']), lower=int(v['lower']),
                                   ambiguous=int(v['ambiguous']), late=int(v['late']),
                                   **{k+'_20':int(v['loss'][u]) for u, k in enumerate(READERS)}))
        blocks.append(counter)
        print('EXCHANGE_SCORE', j, flush=True)
    merged = {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    return dict(**design, **merged), checks, strata


def aggregate(data):
    rows = []
    for p, c in product(range(2), range(len(CLOCKS))):
        total = {k:v[data['keep'], p, c].sum(0) for k, v in data.items() if v.ndim >= 3}
        n = int(total['n'])
        assert n == 46080*(1+2*p)
        for j, head in enumerate(READERS):
            loss = int(total['loss'][j])
            floor = int(total['lower'])
            assert loss == int(19*total['accurate'][j]+total['inaccurate'][j])
            rows.append(dict(panel='SA'[p], clock=CLOCKS[c], reader=head, n=n,
                             expected20=loss, error_pct=5*loss/n, lower=floor,
                             lower_pct=100*floor/n, extra20=loss-20*floor,
                             **{k:int(total[k]) for k in ('twins', 'late', 'ambiguous', 'conflicts',
                                  'classes', 'left', 'right', 'dual', 'fused_excluded',
                                  'fallback', 'protected_excluded', 'failed')}))
    return rows


def confidence(data):
    rows = []
    for p, c, j in product(range(2), range(7), range(3)):
        i = data['keep'], p, c
        rows.append(dict(panel='SA'[p], clock=CLOCKS[c], reader='HKJ'[j],
                         n=int(data['n'][i].sum()), ambiguous=int(data['ambiguous'][i].sum()),
                         **{k:int(data[k][i+(j,)].sum()) for k in
                            ('raw_wrong', 'high', 'high_wrong', 'high_ambiguous', 'high_ambiguous_wrong')}))
    return rows


def comparisons(data):
    refs = [('U', '-'), ('Phase', '-'), ('U', 'J'), ('Phase', 'J'),
            ('Q', 'K'), ('Q', 'H'), ('Q', 'E'), ('Q', 'G'), ('Q', 'B'),
            ('Phase', 'G'), ('Phase', 'B')]
    rows = []
    for p, (clock, against) in product(range(2), refs):
        j = len(rows)
        n = 46080*(1+2*p)
        budget = n*(1 if against == '-' else 20)
        def value(c, who):
            pos = data['keep'], p, CLOCKS.index(c)
            return data['lower'][pos] if who == '-' else data['loss'][pos+(READERS.index(who),)]
        head = '-' if against == '-' else 'J'
        x = value(clock, against)-value('Q', head)
        assert x.shape == (360,)
        a, b = int((x > 0).sum()), int((x < 0).sum())
        count = min(2**(a+b), 2*sum(math.comb(a+b, k) for k in range(min(a, b)+1)))
        dist = samples(x, 58+j)
        lo, total, hi = int(dist[499]), int(x.sum()), int(dist[19499])
        verdict = 'unresolved'
        if count*440 < 2**(a+b):
            if min(lo, total, a-b) > 0:
                verdict = 'better'
            if max(hi, total, a-b) < 0:
                verdict = 'worse'
        rows.append(dict(index=j, panel='SA'[p], clock='Q', reader=head,
                         endpoint='lower' if head == '-' else 'error', reference=clock,
                         against=against, wins=a, losses=b, ties=360-a-b,
                         net=total, lower=lo, upper=hi, denominator=budget,
                         gain_pp=100*total/budget, lower_pp=100*lo/budget, upper_pp=100*hi/budget,
                         p=count/(2**(a+b)), verdict=verdict,
                         paired=sha256(x.astype('<i4').tobytes()).hexdigest(),
                         draws=sha256(dist.astype('<i4').tobytes()).hexdigest()))
    assert len(rows) == 22
    return rows


def main(lock):
    data, checks, strata = collect(lock)
    f = HERE/'groups.npz'
    if not f.exists():
        save(f, **data)
    saved = load(f)
    assert set(saved) == set(data)
    for k in data:
        same(data[k], saved[k])
    table('safety.csv', checks)
    table('strata.csv', strata)
    table('results.csv', aggregate(data))
    table('confidence.csv', confidence(data))
    table('contrasts.csv', comparisons(data))
    summary = dict(lock=lock, clocks=CLOCKS, readers=READERS)
    for name in ['all', 'released']:
        v = [row for row in checks if row['subset'] == name]
        pick = data['keep'] if name == 'released' else np.ones(400, bool)
        n = int(pick.sum())
        count = int(data['failure'][pick].sum())
        total = {k:sum(row[k] for row in v) for k in ('packets', 'invalid', 'alarm',
                     'excluded', 'outside', 'failed', 'paths', 'erased')}
        assert total['packets'] == 1024*n
        assert (count > 0) == (total['failed'] > 0)
        summary[name] = dict(groups=n, failing_groups=count, max_error=max(row['max_error'] for row in v),
                             upper95_if_zero=None if count else 1-.05**(1/n), **total)
    dump(HERE/'summary.json', summary)
    print('EXCHANGE_COUNTS', summary['released'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', required=True)
    main(parser.parse_args().lock)
