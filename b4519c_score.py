"""B45.19c. Score an already published lock. All costs are integer twentieths."""
import argparse
from hashlib import sha256
from itertools import product
from math import comb
from unittest.mock import patch
import numpy as np

from b4518_core import load, save, dump, same
import b4518d_score as old
from b4519b_score import summarize
from b4519c_design import (HERE, LAWS, ARMS, CASE, ROWS, HEADS, CLOCKS, SHARDS,
                           paths, verify)
from b4519c_policy import STRATA

TYPES = [x for pair in ARMS for x in pair]
PART = ['V', 'Rnet', 'D', 'Mix']
FOCUS = [HEADS.index(x) for x in PART]
COLUMNS = ['classes', 'ambiguous', 'tied', 'floor', 'witness_rows', 'missed']
PAIR = ROWS.reshape(40, 2, 2, 2, 4, 4, 2)[:, :, :, ::-1, :, :, ::-1].ravel()


def table(name, rows):
    with patch.object(old, 'HERE', HERE):
        old.table(name+'.csv', rows)


def screen(raw, out, block, clock, planes):
    """Replay the original protection test with the new sources on each eye."""
    todo = [0, 1]

    def feed(link, flip, i, r, m, event, world, slots):
        eye = todo.pop(0)
        same(event, 4*CASE[3]+CASE[4+eye])
        turns = np.array([s[eye] == 'O' for s in ARMS[block]])[event//4]
        other = 2*(eye+1)+np.where(turns, 1-world, world)
        stamps = np.array([5, 6, 8, 9])[event % 4]
        output = []
        for j, t in enumerate(slots[5:]):
            order = ((m == 1) & (flip[i] == j+1)).astype(int)
            pick = np.where(t == stamps, other, world)
            output.append(link[i, r, order, pick, t-5])
        return np.column_stack(output)

    with patch.object(old, 'feed', feed):
        answer = old.screen(raw, out, CASE, clock, planes)
    assert not todo
    return answer


def evaluate(raw, out, block, law, planes):
    i, r, mode, arm, left, right, w = CASE
    a, b = [screen(raw, out, block, k, planes) for k in range(2)]
    y = a[0]
    same(y, b[0])
    guard = {k:np.stack([a[2][k], b[2][k]], 1) for k in a[2]}
    more = np.concatenate([out['extra'], out['added']], 2)
    assert np.isin(more, [0, 1]).all()
    assert (out['mask'][:, :, None] & (1 << more)).all()
    pred = np.concatenate([out['policies'], np.repeat(more[..., None], 2, 3)], 2)
    assert pred.shape == (10240, 2, 18, 2)
    status = (mode[:, None] == 1) & (raw['flip'][i, None] == out['address']+1)
    err = pred != y[:, None, None, None]
    weighted = np.where(status[..., None, None], err[..., ::-1], err)
    loss = 19*weighted[..., 0]+weighted[..., 1]
    same(loss[:, 0, :8], a[1]['loss'])
    same(loss[:, 1, :8], b[1]['loss'])
    logits = np.concatenate([out['margins'][:, :, 2:3], out['values'][:, :, [2, 5]]], 2)
    high = abs(logits) >= np.log(19.)
    layers = out['layer'][:, :, None] == np.arange(4)
    assert layers.sum(2).min() == 1
    per = dict(loss=loss, dual=out['mask'] == 3, fallback=~np.isin(out['native'], [1, 2, 3]),
               high=high, high_wrong=high & (loss[:, :, [4, 12, 15]] == 20),
               routing=out['stages'] != (law[0] != 'F'),
               layer_n=layers, layer_loss=layers[..., None]*loss[:, :, None, FOCUS])
    clocks = out['timings']
    same(clocks[:, :4], out['choice'][:, [0, 1, 11, 7]])
    assert np.isin(clocks, [0, 1]).all()
    data = {k:old.group_sum(v[ROWS[:, None], clocks], CASE) for k, v in per.items()}
    data['n'] = old.group_sum(np.ones_like(clocks), CASE)
    data['late'] = old.group_sum(clocks, CASE)
    data['vs_I'] = old.group_sum(clocks != clocks[:, 2:3], CASE)
    ids = out['key'][out['lookup']]
    # All first five images and nominal metadata are fixed within (i, rig, mode, law).
    pixels = planes[ids, [0, 1]].transpose(1, 0, 2, 3).reshape(len(i), 2, 8)
    packets = dict(pixels=pixels, pred=pred, address=out['address'], mask=out['mask'],
                   status=status, clock=clocks, y=y)
    return data, guard, packets


def collisions(items, law):
    """Hide both the event times and the four source types. Group only on visible history
    plus fixed background information, giving the ideal reader a conservative advantage.
    """
    packed = {key:np.concatenate([p[key] for p in items]) for key in items[0]}
    i, r, m, _, l, h, _ = np.tile(CASE, (1, 2))
    n = len(i)
    row = np.arange(n)
    other = np.r_[PAIR, PAIR+len(PAIR)]
    truth = packed['y'].astype(int)
    same(truth, 1-truth[other])
    active = 0 if law[0] == 'F' else 3
    values = []
    for clock in packed['clock'].T:
        ix = row, clock
        word = np.column_stack([i, r, m, clock, packed['pixels'][ix]])
        keys, first, ids, mass = np.unique(word, axis=0, return_index=True, return_inverse=True,
                                            return_counts=True)
        ids = ids.ravel()
        positive = np.bincount(ids, weights=truth).astype(int)
        minority = np.minimum(positive, mass-positive)
        for k in ('address', 'status', 'mask', 'pred'):
            x = packed[k][ix]
            same(x, x[first][ids])
        wrong_window = clock != int(active == 3)
        double = wrong_window & (l == active) & (h == active)
        same(double[other], double)
        same(ids[double], ids[other[double]])

        def add(group, weight):
            return np.bincount(group, weights=weight, minlength=40).astype('i4')
        g = keys[:, 0]
        count = np.column_stack([add(g, np.ones(len(g))), add(g, mass*(minority > 0)),
                                 add(g, mass*(2*minority == mass)), add(g, minority),
                                 add(i, double), add(i, wrong_window)])
        assert (count[:, 3]*2 >= count[:, 4]).all()
        values.append(count)
    return np.stack(values, 1)


def collect(members):
    pieces, failed, safety = [], [], []
    for j in range(SHARDS):
        part = slice(j*40, (j+1)*40)
        chunks, issues = [], []
        for law in LAWS:
            raw_file, *outputs = paths(law, j)
            raw = load(raw_file)
            for k, v in members.items():
                same(raw[k], v[part])
            planes = old.symbols(raw)
            items, results = [], []
            for block, f in enumerate(outputs):
                group, guard, inputs = evaluate(raw, load(f), block, law, planes)
                issues.append(guard['failed'].reshape(40, -1).any(1))
                for subset in ('all', 'released'):
                    use = np.ones(len(ROWS), bool) if subset == 'all' else raw['keep'][CASE[0]]
                    safety.append(dict(shard=j, law=law, block=block, subset=subset,
                                       **summarize(guard, use)))
                items.append(inputs)
                results.append(group)
            cur = {k:np.concatenate([p[k] for p in results], 1) for k in results[0]}
            cur['bounds'] = collisions(items, law)
            assert (cur['loss'].sum((1, 2)) >= 20*cur['bounds'][:, :, 3:4]).all()
            chunks.append(cur)
            print('TRUST_COUNT', j, law, flush=True)
        pieces.append({k:np.stack([v[k] for v in chunks], 1) for k in chunks[0]})
        failed.append(np.logical_or.reduce(issues))
    g = {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    g.update(**members, failure=np.concatenate(failed))
    assert g['loss'].shape == (120, 6, 4, 2, 6, 18)
    assert g['bounds'].shape == (120, 6, 6, 6)
    same(g['layer_n'].sum(-1), g['n'])
    same(g['layer_loss'].sum(-2), g['loss'][..., FOCUS])
    return g, safety


def contrast(index, name, base, measure, sample, v, total):
    n = len(v)
    assert v.shape == (108,) and v.dtype.kind == 'i'
    wins, losses = int((v > 0).sum()), int((v < 0).sum())
    eff = wins+losses
    p = min(1., 2*sum(comb(eff, j) for j in range(min(wins, losses)+1))/2**eff)
    rng = np.random.default_rng([451921, index])
    counts = v[rng.integers(0, n, (20000, n))].sum(1)
    lo, hi = np.sort(counts)[[499, 19499]]
    net = int(v.sum())
    verdict = 'unresolved'
    if p < .05/28:
        if wins > losses and net > 0 and lo > 0:
            verdict = 'better'
        if wins < losses and net < 0 and hi < 0:
            verdict = 'worse'
    return dict(index=index, candidate=name, reference=base, metric=measure, sample=sample,
                denominator=total, wins=wins, losses=losses, ties=n-eff, net20=net,
                lower20=int(lo), upper20=int(hi), gain_pp=5*net/total, lower_pp=5*lo/total,
                upper_pp=5*hi/total, p=p, verdict=verdict,
                paired=sha256(v.astype('<i8').tobytes()).hexdigest())


def comparisons(g):
    tests = []
    def add(name, base, vector, measure='error', sample='All'):
        total = 82944 if sample == 'OO' else 331776
        tests.append(contrast(len(tests), name, base, measure, sample, vector, total))

    def cost(k, head, arm=slice(None)):
        return g['loss'][g['keep']][:, :, arm, :, k, HEADS.index(head)].reshape(108, -1).sum(1)

    for head in ['G', 'B', 'J', 'T2', 'M6', 'V', 'D', 'Rnet']:
        add('I-Mix', 'I-'+head, cost(2, head)-cost(2, 'Mix'))
    for head in ('V', 'D'):
        add('I-Mix', 'I-'+head, cost(2, head, 0)-cost(2, 'Mix', 0), sample='OO')
    for subset in (1, 2):
        x = g['layer_loss'][g['keep']][:, :, :, :, 2, subset].sum((1, 2, 3), dtype='i8')
        add('I-Rnet', 'I-V', x[:, 0]-x[:, 1], 'contribution', STRATA[subset])
    floor = 20*g['bounds'][g['keep']][:, :, :, 3].sum(1, dtype='i8')
    for k in (2, 4, 0, 1):
        add('A6', CLOCKS[k], floor[:, k]-floor[:, 5], 'pixel_floor')
    for k in (2, 4, 0, 1):
        add('A6-V', CLOCKS[k]+'-V', cost(k, 'V')-cost(5, 'V'))
    for k, head in [(5, 'G'), (5, 'B'), (5, 'M6'), (5, 'Rnet'), (2, 'G'), (2, 'B')]:
        add('A6-V', CLOCKS[k]+'-'+head, cost(k, head)-cost(5, 'V'))
    for head in ('Rnet', 'Mix'):
        add('A6-'+head, 'I-'+head, cost(2, head)-cost(5, head))
    assert len(tests) == 28
    return tests


def report(g, safety, lock):
    tests = comparisons(g)
    rows, strata, floors = [], [], []
    keep = g['keep']
    for common in ('All', 'F', 'L', 'R'):
        laws = np.array([common == 'All' or law[0] == common for law in LAWS])
        bounds = g['bounds'][keep][:, laws].sum((0, 1))
        for k, name in enumerate(CLOCKS):
            floors.append(dict(motion=common, clock=name, n=55296*int(laws.sum()),
                               **dict(zip(COLUMNS, bounds[k], strict=True))))
        work = {key:g[key][keep][:, laws].sum((0, 1), dtype='i8') for key in
                ['n', 'loss', 'layer_n', 'layer_loss', 'late', 'vs_I', 'dual', 'fallback',
                 'high', 'high_wrong']}
        for arm, panel in product(['All', *TYPES], ['All', 'S', 'A']):
            aa = slice(None) if arm == 'All' else [TYPES.index(arm)]
            pp = slice(None) if panel == 'All' else [['S', 'A'].index(panel)]
            now = {key:v[aa][:, pp].sum((0, 1)) for key, v in work.items()}
            for k, name in enumerate(CLOCKS):
                n = int(now['n'][k])
                if common == panel == 'All':
                    assert n == (331776 if arm == 'All' else 82944)
                start = dict(motion=common, arm=arm, panel=panel, clock=name)
                for h, head in enumerate(HEADS):
                    loss = int(now['loss'][k, h])
                    col = ['J', 'Plain', 'Rnet']
                    high = {x:now[x][k, col.index(head)] if head in col else ''
                            for x in ('high', 'high_wrong')}
                    rows.append(dict(**start, reader=head, n=n, wrong20=loss, pct=5*loss/n,
                                     **high, **{x:now[x][k] for x in
                                               ('late', 'vs_I', 'dual', 'fallback')}))
                for j, label in enumerate(STRATA):
                    v = now['layer_loss'][k, j]
                    assert (v % 20 == 0).all()
                    strata.append(dict(**start, layer=label, n=now['layer_n'][k, j],
                                       **dict(zip(PART, v//20, strict=True))))
    def success(a, b):
        return not g['failure'].any() and all(tests[t]['verdict'] == 'better' for t in (a, b))
    record = dict(lock=lock, clocks=CLOCKS, arms=TYPES, heads=HEADS, laws=LAWS,
                  part=PART, layers=STRATA, bounds=COLUMNS, tests=len(tests),
                  reader_pass=success(5, 6), timing_pass=success(12, 16),
                  vs_D6=success(13, 17))
    for label in ('all', 'released'):
        use = keep if label == 'released' else np.ones(120, bool)
        n = int(use.sum())
        m = [row for row in safety if row['subset'] == label]
        fail = int(g['failure'][use].sum())
        record[label] = dict(groups=n, group_failure=fail, max_error=max(r['max_error'] for r in m),
                             upper95_if_zero=1-.05**(1/n) if fail == 0 else None,
                             **{k:sum(r[k] for r in m) for k in
                                ('failed', 'alarm', 'outside', 'paths', 'erased', 'invalid',
                                 'excluded', 'packets')})
    for name, batch in zip(['safety', 'results', 'layers', 'bounds', 'contrasts'],
                           [safety, rows, strata, floors, tests], strict=True):
        table(name, batch)
    dump(HERE/'summary.json', record)
    print('TRUST_VERDICT', record['reader_pass'], record['timing_pass'], record['vs_D6'])


def score(lock):
    members = verify(lock)
    g, safety = collect(members)
    dest = HERE/'groups.npz'
    if not dest.exists():
        save(dest, **g)
    old_g = load(dest)
    assert set(old_g) == set(g)
    for k, v in old_g.items():
        same(g[k], v)
    report(g, safety, lock)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    score(ap.parse_args().lock)
