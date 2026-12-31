"""Score the fixed B45.18a cameras and decisions only after their public seal."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
from itertools import product
import json
import math
import numpy as np
from b4518_core import ROOT, REPO, digest, dump, load, save, same, LAWS
from b4518p_design import HERE, scheduled_files, scene
from b4518i_score import CLOCKS, METHODS, evaluate_all, numbers


def table(name, rows):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    b = stream.getvalue().encode('utf-8')
    file = HERE/name
    if not file.exists():
        with file.open('xb') as f:
            f.write(b)
    assert file.read_bytes() == b


def bank(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    ledger = json.loads((HERE/'bound.json').read_bytes())
    for path, h in ledger.items():
        assert digest(REPO/path) == h, path
    for law, j in product(LAWS, range(10)):
        for file in scheduled_files(law, j):
            assert file.relative_to(REPO).as_posix() in ledger
    group = load(HERE/'design.npz')
    assert len(np.unique(group['seed'])) == 400 and group['keep'].sum() == 360
    return group


def collect(lock):
    meta = bank(lock)
    values = {k:meta[k] for k in ('seed', 'keep')}
    failure = np.zeros(400, bool)
    stats = Counter()
    strata, guard, pairs, swaps = [], [], [], []
    for j in range(10):
        sl = slice(40*j, 40*j+40)
        keep = meta['keep'][sl]
        primary = {}
        for law in LAWS:
            for p, profile in enumerate('NW'):
                # F is unchanged and counted once per condition.
                if not p or law[0] == 'D':
                    raw, pred = scene(law, j, profile)
                    for k in meta:
                        same(raw[k], meta[k][sl])
                    data, safety, truth = evaluate_all(raw, pred, stats)
                # Changing the smear can reverse the ordering of the two
                # measured centres at entry. Compare physical, not detector, IDs.
                centers = pred['prefix'][:, :, 4]
                axis = raw['actual'][:, 0, 4, 1]-raw['actual'][:, 0, 4, 0]
                order = ((centers[:, :, 1]-centers[:, :, 0])*axis[:, None]).sum(2) < 0.
                canonical = truth.reshape(40, 2, 2, 8, 2).astype(bool) ^ order[:, :, None, None, None]
                if p == 0:
                    normal = canonical.copy()
                    before = order.copy()
                else:
                    same(canonical, normal)
                    if law.startswith('D'):
                        stats['entry_order_changes'] += int((before != order).sum())
                flags = np.concatenate([pred['choice'], pred['extra']], axis=-1)
                # Extra accounting only. Exchange the two saved schedules, holding
                # H and the pixels at each potential action fixed. No policy sees
                # an unchosen exposure. Crossed cells are not deployable policies.
                ids = truth.reshape(40, 2, 2, 8, 2, 1)
                misses = pred['policies'][..., 4, 0] != ids
                picked = np.take_along_axis(misses, flags, axis=-1)
                same(picked.sum(axis=4)*20, data['loss'][..., 4])
                if not p:
                    old_misses, old_flags, old_picked = misses, flags, picked
                else:
                    on_new = np.take_along_axis(misses, old_flags, axis=-1)
                    on_old = np.take_along_axis(old_misses, flags, axis=-1)
                    for a, arm in enumerate('RM'):
                        for c, clock in enumerate(CLOCKS):
                            def count(x):
                                return int(x[keep, :, :, a*4:a*4+4, :, c].sum())
                            swaps.append(dict(arm=arm, law=law, block=j, clock=clock, n=36*32,
                                NN=count(old_picked), NW=count(on_old), WN=count(on_new), WW=count(picked),
                                changes=count(old_flags != flags), rescued=count(old_picked & ~picked),
                                lost=count(~old_picked & picked)))
                failed = safety['failed']
                failure[sl] |= failed.reshape(40, -1).any(1)
                for a, arm in enumerate('RM'):
                    events = slice(a*4, a*4+4)
                    info = dict(arm=arm, panel=profile, law=law, block=j)
                    for k, v in data.items():
                        collapsed = v[:, :, :, events].sum(axis=(1, 2, 3), dtype='i4')
                        if k not in values:
                            values[k] = np.zeros((2, 2, 400, *collapsed.shape[1:]), 'i4')
                        values[k][a, p, sl] += collapsed
                    for population, use in [('all', slice(None)), ('released', keep)]:
                        items = {k:v[use, :, :, events] for k, v in safety.items()}
                        guard.append(dict(**info, population=population, n=items['failed'].size,
                            **{k:int(v.sum()) for k, v in items.items() if k != 'max_error'},
                            max_error=float(items['max_error'].max())))
                    critical = int(law[0] == 'D')
                    index = a*4+3*critical
                    active = flags[:, :, :, index]
                    same(active[..., 0, :], active[..., 1, :])
                    act = active[..., 0, :].astype(bool)
                    token = (law[1:], a, p)
                    if law[0] == 'F':
                        primary[token] = act
                    else:
                        first = primary[token]
                        for c, clock in enumerate(CLOCKS):
                            left, right = first[..., c], act[..., c]
                            for pop, use in [('all', slice(None)), ('released', keep)]:
                                x, y = left[use], right[use]
                                pairs.append(dict(**info, clock=clock, population=pop, n=x.size,
                                        both_right=int((~x & y).sum()), both_wrong=int((x & ~y).sum()),
                                        early_early=int((~x & ~y).sum()), late_late=int((x & y).sum())))
                    pivotal = active[keep]
                    same(pivotal[..., 0, :], pivotal[..., 1, :])
                    missed = (pivotal[..., 0, :] != critical).sum((0, 1, 2))
                    allv = {k:v[keep, :, :, events].sum(axis=(0, 1, 2, 3)) for k, v in data.items()}
                    same(missed, allv['twins'])
                    for c, clock in enumerate(CLOCKS):
                        strata.append(dict(**info, clock=clock, pairs=36*16,
                              pivotal=36*4, twins=int(missed[c]), late=int(allv['late'][c]),
                              **{r+'20':int(allv['loss'][c, k]) for k, r in enumerate(METHODS)}))
        print('PAUSE_SCORE', j, flush=True)
    values['failure'] = failure
    target = HERE/'groups.npz'
    if not target.exists():
        save(target, **values)
    saved = load(target)
    assert set(saved) == set(values)
    for k, v in values.items():
        same(saved[k], v)
    table('strata.csv', strata)
    table('guard.csv', guard)
    table('pairs.csv', pairs)
    table('swaps.csv', swaps)
    cells = numbers(values)
    for row in cells:
        if row['panel'] == 'Q':
            row['panel'] = 'W'
    table('results.csv', cells)
    return values, stats, guard


def test(values, arm, panel, ref, reader, idx, control=None):
    a = 'RM'.index(arm)
    twin = reader == '-'

    def sample(p, tick, who):
        loc = a, 'NW'.index(p), values['keep'], CLOCKS.index(tick)
        if twin:
            return values['twins'][loc]
        return values['loss'][loc+(METHODS.index(who),)]
    before = control or panel
    delta = sample(before, ref, reader)-sample(panel, 'U', 'H')
    assert delta.shape == (360,)
    win = int((delta > 0).sum())
    lose = int((delta < 0).sum())
    n = win+lose
    tail = 2*sum(math.comb(n, j) for j in range(min(win, lose)+1))
    pvalue = min(1., tail/2**n)
    generator = np.random.default_rng([451818, idx])
    draws = []
    for _ in range(50):
        picks = generator.integers(0, 360, (400, 360), dtype='i8')
        draws.append(delta[picks].sum(1))
    boot = np.sort(np.concatenate(draws))
    lo, hi, net = int(boot[499]), int(boot[19499]), int(delta.sum())
    label = 'unresolved'
    if 800*tail < 2**n:
        if min(lo, net, win-lose) > 0:
            label = 'better'
        if max(hi, net, win-lose) < 0:
            label = 'worse'
    denom = 23040 if twin else 46080*20
    return dict(index=idx, arm=arm, panel=panel, reference_panel=before, reference=ref,
                against=reader, endpoint='twins' if twin else 'error', net=net, lo=lo, hi=hi,
                denominator=denom, gain_pp=100*net/denom, lower_pp=100*lo/denom,
                upper_pp=100*hi/denom, wins=win, losses=lose, ties=360-n, p=pvalue,
                verdict=label, paired_sha256=sha256(delta.astype('<i4').tobytes()).hexdigest(),
                boot_sha256=sha256(boot.astype('<i4').tobytes()).hexdigest())


def main(lock):
    values, stats, guard = collect(lock)
    tests = []
    for arm, panel in product('RM', 'NW'):
        for ref, reader in [('C', '-'), ('V', '-'), ('U', 'G'), ('U', 'B'), ('U', 'T'),
                            ('Phase', 'G'), ('Phase', 'B'), ('C', 'H'), ('V', 'H')]:
            tests.append(test(values, arm, panel, ref, reader, len(tests)))
    for arm, reader in product('RM', ('-', 'H')):
        tests.append(test(values, arm, 'W', 'U', reader, len(tests), control='N'))
    assert len(tests) == 40
    table('contrasts.csv', tests)
    bad = int(values['failure'].sum())
    upper = None if bad else -math.expm1(math.log(.05)/360)
    safe = not bad and upper < .01

    def wins(positions):
        return safe and all(tests[9*i+k]['verdict'] == 'better' for i in range(4) for k in positions)
    outcomes = dict(degradation_M=all(tests[i]['verdict'] == 'worse' for i in (38, 39)),
                    specified=wins([2, 3, 5, 6]), simple=wins([1, 8]), template=wins([4]))
    population = [v for v in guard if v['population'] == 'all']
    unique = [v for v in population if v['panel'] == 'N' or v['law'].startswith('D')]
    facts = {m:dict(inputs=sum(x['n'] for x in rows), paths=sum(x['paths'] for x in rows),
               excluded=sum(x['excluded'] for x in rows), erased=sum(x['erased'] for x in rows))
             for m, rows in [('unique', unique), ('by_condition', population)]}
    files = ['swaps.csv', 'pairs.csv', 'groups.npz', 'results.csv', 'guard.csv', 'strata.csv', 'contrasts.csv']
    summary = dict(sha256={k:digest(HERE/k) for k in files}, lock=lock, comparisons=40,
                   failed=bad, released_failed=int(values['failure'][values['keep']].sum()),
                   upper95=upper, passed=safe, claims=outcomes, max_position=max(x['max_error'] for x in population),
                   **facts, **stats)
    dump(HERE/'summary.json', summary)
    print('PAUSE_RESULT', json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', required=True)
    main(parser.parse_args().lock)
