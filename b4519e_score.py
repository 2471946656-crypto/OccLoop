"""Score the published risk lock. Paired counts stay integral until display."""
import argparse
from hashlib import sha256
from math import comb
from unittest.mock import patch
import numpy as np
import b4518d_score as groups
import b4519c_score as base
from b4519d_score import join
from b4518_core import save, load, dump, same
from b4519e_meter import NBINS
from b4519e_policy import risks
from b4519e_design import (HERE, CLOCKS, HEADS, CASE, ROWS, LAWS, SHARDS, paths, part,
                           verify, model)

J = HEADS.index('Joint')
Z = CLOCKS.index('Z')
S = CLOCKS.index('Shield')
PRIMARY = ['014', '034', 'I', 'A6', 'Mean', 'Peak', 'Gap', 'Pair', 'Pooled', 'Open']
SETS = ['Macro', 'FD', 'FN', 'FK', 'F', 'D', 'N', 'K', 'Unique', *LAWS,
        'Independent', 'Common', 'Standard', 'Degraded', 'Long', 'Short']
EXTRA = ['score', 'wait', 'recover', 'damage', 'spent', 'bins', 'native_miss']


def table(name, rows):
    with patch.object(groups, 'HERE', HERE):
        groups.table(name+'.csv', rows)


def sum_rows(x):
    return x.reshape(40, -1, *x.shape[1:]).sum(1, dtype='i4')


def cost(x):
    return 19*x[..., 0]+x[..., 1]


def extend(packet, out, data):
    clocks = np.column_stack([packet['clock'], out['added_times']])
    assert np.isin(clocks, [0, 1]).all()
    packet['clock'] = clocks
    err = packet['pred'] != packet['y'][:, None, None, None]
    normal = np.where(packet['status'][..., None, None], err[..., ::-1], err)
    chosen = normal[ROWS[:, None], clocks]
    ref = chosen[:, Z:Z+1]
    score = sum_rows(cost(chosen))
    same(score[:, :6], data['loss'].sum((1, 2)))
    hit = sum_rows(cost(ref & ~chosen))
    harm = sum_rows(cost(~ref & chosen))
    same(hit-harm, score[:, Z:Z+1]-score)
    fallback = ~np.isin(out['native'], [1, 2, 3])
    advance = (clocks == 0) & (clocks[:, Z:Z+1] == 1)
    at_zero = (CASE[4:6] == 0).sum(0)
    early, late = normal[:, 0, J], normal[:, 1, J]
    benefit, damage = cost(late & ~early), cost(early & ~late)
    info = np.column_stack([np.ones_like(benefit), benefit, damage])
    spent = np.stack([sum_rows(info[:, None]*((at_zero[:, None] == a) & advance)[..., None])
                      for a in range(3)], axis=2)
    same(spent[:, 6:, :, 1].sum(2), hit[:, 6:, J])
    same(spent[:, 6:, :, 2].sum(2), harm[:, 6:, J])
    bins = np.zeros((40, NBINS, 2, 3), 'i4')
    for k, use in enumerate([clocks[:, Z] == 1, advance[:, S]]):
        np.add.at(bins[:, :, k], (CASE[0, use], out['cell'][use]), info[use])
    same(bins[:, :, 1].sum(1), spent[:, S].sum(1))
    return dict(score=score, wait=sum_rows(clocks), recover=hit, damage=harm, spent=spent,
                bins=bins, native_miss=sum_rows(fallback[ROWS[:, None], clocks]))


def collect(members):
    pieces, flags, safety = [], [], []
    for j in range(SHARDS):
        chunks, bad = [], []
        for law in LAWS:
            src, *files = paths(law, j)
            raw = load(src)
            for k, v in part('test', j, law).items():
                same(raw[k], v)
            planes = groups.symbols(raw)
            results, additions, items = [], [], []
            for b, file in enumerate(files):
                out = load(file)
                data, guard, packets = base.evaluate(raw, out, b, law, planes)
                bad.append(guard['failed'].reshape(40, -1).any(1))
                for label in ('all', 'released'):
                    use = CASE[0] >= 0 if label == 'all' else raw['keep'][CASE[0]]
                    safety.append(dict(shard=j, law=law, block=b, subset=label,
                                       **base.summarize(guard, use)))
                join(data, packets, out)
                additions.append(extend(packets, out, data))
                results.append(data)
                items.append(packets)
            chunk = {k:np.concatenate([r[k] for r in results], 1) for k in results[0]}
            chunk.update({k:additions[0][k]+additions[1][k] for k in EXTRA})
            chunk['bounds'] = base.collisions(items, law)
            assert (chunk['score'] >= 20*chunk['bounds'][:, :, 3:4]).all()
            chunks.append(chunk)
            print('RISK_COUNT', j, law, flush=True)
        pieces.append({k:np.stack([a[k] for a in chunks], 1) for k in chunks[0]})
        flags.append(np.logical_or.reduce(bad))
    g = {k:np.concatenate([a[k] for a in pieces]) for k in pieces[0]}
    g.update(**members, failure=np.concatenate(flags))
    assert g['score'].shape == (160, 8, 13, 27)
    same(g['wait'][:, :, :6], g['late'].sum((2, 3)))
    return g, safety


def weights(g, label):
    if label not in SETS:
        raise ValueError(label)
    keep = g['keep'].copy()
    if label in ('Independent', 'Common'):
        keep &= g['common'] == (label == 'Common')
    if label in ('Standard', 'Degraded'):
        keep &= g['degraded'] == (label == 'Degraded')
    if label in LAWS:
        w = [int(x == label) for x in LAWS]
    elif label in ['FD', 'FN', 'FK', 'F', 'D', 'N', 'K']:
        w = [int(x[0] in label) for x in LAWS]
    elif label == 'Unique':
        w = [1]*8
    else:
        w = [(3 if x[0] == 'F' else 1)*int(
            label not in ['Long', 'Short'] or int(x[1]) == (label == 'Short')) for x in LAWS]
    return keep, np.array(w), 3 if max(w) == 3 else 1


def totals(g, label):
    keep, w, div = weights(g, label)
    def total(k):
        return sum(int(a)*g[k][keep, j].astype('i8') for j, a in enumerate(w) if a)
    n = int(keep.sum()*512*w.sum()//div)
    return dict(**{k:total(k) for k in [*EXTRA, 'bounds']},
                seed=g['seed'][keep], n=n, div=div)


def contrast(index, ref, reader, label, data):
    diff = data['score'][:, CLOCKS.index(ref), HEADS.index(reader)]-data['score'][:, S, J]
    name = 'Joint'
    if 16 <= index < 32:
        name = 'Fixed'
        diff = data['score'][:, CLOCKS.index(ref), HEADS.index(reader)]-data['score'][:, S, HEADS.index(name)]
    assert diff.shape == (144,)
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    p = min(1., 2*sum(comb(wins+losses, k) for k in range(min(wins, losses)+1))/2**(wins+losses))
    rng = np.random.default_rng([451940, index])
    dist = np.zeros(20000, 'i8')
    for part in diff.reshape(4, 36):
        dist += part[rng.integers(0, 36, size=(20000, 36))].sum(1)
    low, high = map(int, np.sort(dist)[[499, 19499]])
    num = int(diff.sum())
    verdict = 'unresolved'
    if p < .05/36:
        if wins > losses and min(low, num) > 0:
            verdict = 'better'
        if wins < losses and max(high, num) < 0:
            verdict = 'worse'
    unit = 20*data['div']
    return dict(index=index, method='Shield-'+name, reference=ref+'-'+reader, subset=label,
                n=data['n'], unit=unit, wins=wins, losses=losses, ties=144-wins-losses,
                p=p, net=num, low=low, high=high, gain_pp=100*num/(unit*data['n']),
                worst=int(diff.min()), worst_seed=int(data['seed'][diff.argmin()]), verdict=verdict,
                paired=sha256(diff.astype('<i8').tobytes()).hexdigest())


def compare(by):
    tests = []
    def add(ref, h, label):
        tests.append(contrast(len(tests), ref, h, label, by[label]))
    for head in ['Joint', 'Fixed']:
        for name in PRIMARY:
            add(name, head, 'Macro')
        for label in ['FD', 'FN', 'FK']:
            for name in ['I', 'A6']:
                add(name, head, label)
    for h in ['G', 'B', 'Fixed', 'V']:
        add('Shield', h, 'Macro')
    assert len(tests) == 36
    return tests


def calibration(by, rule):
    prob = risks(rule)[:, 2]
    report, bins = [], []
    for label, data in by.items():
        for j, pop in enumerate(['ZLate', 'Advance']):
            count = data['bins'].sum(0)[:, j]
            n = count[:, 0]
            size = int(n.sum())
            for k, event in enumerate(['rescue', 'harm']):
                p = prob[:, k]
                y = count[:, k+1]/20.
                predicted = float(n@p)
                observed = float(y.sum())
                brier = float(n@(p*p)+y@(1.-2.*p))
                report.append(dict(subset=label, sample=pop, event=event, div=data['div'],
                                   count=size, predicted=predicted/data['div'],
                                   observed=observed/data['div'],
                                   brier=brier/size if size else '',
                                   cell_ece=float(abs(n*p-y).sum())/size if size else ''))
            if label in ['Macro', 'D', 'N', 'K', 'F']:
                for cell in np.flatnonzero(n):
                    bins.append(dict(subset=label, sample=pop, cell=cell, div=data['div'],
                                     n=n[cell], rescue20=count[cell, 1], harm20=count[cell, 2],
                                     p_rescue=prob[cell, 0], p_harm=prob[cell, 1]))
    table('calibration', report)
    table('cells', bins)


def outcomes(by):
    results, limits, spent, paired = [], [], [], []
    for label, data in by.items():
        div, n = data['div'], data['n']
        unit = div*20
        for k, clock in enumerate(CLOCKS):
            wait = data['wait'][:, k].sum()
            count = data['bounds'][:, k].sum(0)
            limits.append(dict(subset=label, clock=clock, div=div, n=n,
                               **dict(zip(base.COLUMNS, count, strict=True))))
            for a, v in enumerate(data['spent'][:, k].sum(0)):
                spent.append(dict(subset=label, clock=clock, faults_at_six=a, div=div,
                                  advances=v[0], rescue20=v[1], harm20=v[2]))
            for h, head in enumerate(HEADS):
                values = data['score'][:, k, h]
                diff = data['score'][:, Z, h]-values
                wrong = int(values.sum())
                results.append(dict(subset=label, clock=clock, reader=head, n=n, unit=unit,
                                    wrong=wrong, pct=100*wrong/(unit*n), late=wait, div=div,
                                    recovered=data['recover'][:, k, h].sum(),
                                    harmed=data['damage'][:, k, h].sum(),
                                    better=(diff > 0).sum(), worse=(diff < 0).sum(),
                                    worst=diff.min(), worst_seed=data['seed'][diff.argmin()],
                                    native_miss=data['native_miss'][:, k].sum()))
        if label in ('Macro', 'FD', 'FN', 'FK', 'F', 'D', 'N', 'K'):
            for i, seed in enumerate(data['seed']):
                for h in ('Joint', 'Fixed'):
                    paired.append(dict(subset=label, seed=seed, reader=h, unit=unit,
                                       n=n//144, **dict(zip(CLOCKS,
                                       data['score'][i, :, HEADS.index(h)], strict=True))))
    table('results', results)
    table('bounds', limits)
    table('spent', spent)
    table('paired', paired)


def report(g, safety, lock):
    by = {label:totals(g, label) for label in SETS}
    assert by['Macro']['n'] == 294912 and by['Unique']['n'] == 589824
    tests = compare(by)
    table('contrasts', tests)
    table('safety', safety)
    outcomes(by)
    calibration(by, model())
    def better(*ids):
        return all(tests[i]['verdict'] == 'better' for i in ids)
    def miss(label):
        scores = by[label]['score']
        return scores[:, S, J]-scores[:, Z, J]
    limit = {x:bool(miss(x).sum()*1024 <= 20*by[x]['n']) for x in 'DNK'}
    panels = all(tests[i]['net'] >= 0 for i in range(10, 16))
    success = better(2, 3) and panels and all(limit.values()) and not g['failure'].any()
    strong = success and better(4, 5, 6, 7, *range(18, 24))
    record = dict(lock=lock, clocks=CLOCKS, heads=HEADS, laws=LAWS, tests=36,
                  columns=base.COLUMNS, arms=base.TYPES, passed=success, panels=panels,
                  limits=limit, stronger=strong, attribution=strong and better(8, 9),
                  tail=bool(miss('Macro').max() <= 4*60))
    for label in ('all', 'released'):
        use = g['keep'] if label == 'released' else np.ones(160, bool)
        n = int(use.sum())
        m = [v for v in safety if v['subset'] == label]
        bad = int(g['failure'][use].sum())
        record[label] = dict(groups=n, group_failure=bad, max_error=max(r['max_error'] for r in m),
                             upper95_if_zero=1-.05**(1/n) if bad == 0 else None,
                             **{k:sum(r[k] for r in m) for k in
                                ('failed', 'alarm', 'outside', 'paths', 'erased', 'invalid',
                                 'excluded', 'packets')})
        assert record[label]['packets'] == n*8*512*2
    dump(HERE/'summary.json', record)
    print('RISK_VERDICT', success, strong, limit, record['tail'])


def score(lock):
    g, safety = collect(verify(lock))
    path = HERE/'groups.npz'
    if not path.exists():
        save(path, **g)
    stored = load(path)
    assert set(stored) == set(g)
    for k, v in g.items():
        same(stored[k], v)
    report(g, safety, lock)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    score(ap.parse_args().lock)
