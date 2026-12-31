"""Two exact recursions on causal activation times, using lossless stereo data.

The oracle knows one nuisance cell, but not the branch, corruption location
or world. It gives a lower bound on identical pairs, NOT a deployable score.
"""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import io
from itertools import combinations, product
import json
import numpy as np
from b4518_core import ROOT, REPO, digest, dump, load, same, feed, SLOTS
from b4518i_pairs import stereo

HERE = ROOT/'pause'
STATIC = tuple(combinations(range(5), 3))
COST = tuple(sum((4, 1, 0)[len(set(t)&where)] for where in ({0, 1}, {3, 4})) for t in STATIC)


def partition(ids, labels):
    groups = defaultdict(list)
    for k in ids:
        groups[labels[k]].append(k)
    return [tuple(group) for group in groups.values()]


def causal_pairs(obs):
    """Drop any resolved pair and choose the next instant explicitly."""
    def descend(pairs, column):
        children = defaultdict(list)
        for k in pairs:
            if column[2*k] == column[2*k+1]:
                children[column[2*k]].append(k)
        return list(children.values())

    def node(pairs, remaining, lower):
        if not remaining:
            return sum(map(len, descend(pairs, obs[-1])))
        order = 3-remaining
        def cost(t):
            column = obs[1+order*3+t-order]
            return sum(node(group, remaining-1, t+1) for group in descend(pairs, column))
        return min(cost(t) for t in range(lower, 6-remaining))
    return sum(node(group, 3, 0) for group in descend(range(8), obs[0]))


def causal_worlds(obs):
    """Keep all 16 scenarios. Decide to expose or skip each offered instant."""
    @lru_cache(None)
    def solve(ids, instant, used):
        if used == 3:
            leaves = partition(ids, obs[10])
            return sum(sum(i % 2 == 0 and i+1 in group for i in group) for group in leaves)
        assert instant < 5 and 0 <= instant-used <= 2
        take = sum(solve(group, instant+1, used+1)
                   for group in partition(ids, obs[1+instant+2*used]))
        if 5-instant == 3-used:
            return take
        return min(take, solve(ids, instant+1, used))

    first = partition(range(16), obs[0])
    return sum(solve(group, 0, 0) for group in first)


def canonical(tokens):
    code = {}
    return tuple(code.setdefault(k, len(code)) for k in tokens)


@lru_cache(512)
def analyze(obs):
    assert len(obs) == 11 and all(len(row) == 16 for row in obs)
    short, full = causal_pairs(obs), causal_worlds(obs)
    assert short == full
    static = []
    for times in STATIC:
        compare = [obs[0], obs[-1]]+[obs[1+t+2*j] for j, t in enumerate(times)]
        static.append(sum(all(col[i] == col[i+1] for col in compare) for i in range(0, 16, 2)))
    assert short <= min(static)
    # Index 0 is F corrupted at the first window. 12 and 14 are D with the
    # first or second late window missing. Check equality before any future choice.
    shared = all(len({obs[t][k] for k in (0, 1, 12, 13, 14, 15)}) == 1 for t in (0, 1))
    late = len({obs[4][k] for k in (12, 13, 14, 15)}) == 1
    # Each schedule must miss a specified opportunity if the informative
    # window was skipped, even if the exit is always visible.
    forced = True
    for times in STATIC:
        trace = [obs[0], obs[-1]]+[obs[1+t+2*j] for j, t in enumerate(times)]
        for i, needed in ((0, 1), (2, 0), (12, 4), (14, 3)):
            if needed not in times:
                forced &= all(row[i] == row[i+1] for row in trace)
    return short, tuple(static), shared, late, forced


def columns(raw, symbols, arm):
    """Enumerate both observation branches at every reachable ordinal and time.

    Cross-check with the ten original time schedules. Equality keys are exact
    byte strings interned across F and D, not local link numbers or a tolerance.
    """
    z = np.array([symbols.setdefault(x, len(symbols)) for x in stereo(raw)])
    i, rig, mode, fault, world = np.indices((40, 2, 2, 4, 2)).reshape(5, -1)
    event_at = np.array([0, 1, 3, 4])[fault]
    result = []
    for ordinal, offset in product(range(3), range(3)):
        tick = ordinal+offset
        flipped = (mode == 1) & (raw['flip'][i] == ordinal+1)
        src = np.where(event_at == tick, 2+arm, world)
        result.append(z[raw['link'][i, rig, flipped.astype(int), src, tick]])
    flip = (mode == 1) & (raw['flip'][i] == 4)
    result.append(z[raw['link'][i, rig, flip.astype(int), world, 5]])
    observed = np.column_stack(result)
    for times, slots in zip(STATIC, SLOTS, strict=True):
        table = feed(raw['link'], raw['flip'], i, rig, mode, fault+4*arm, world, slots)
        same(z[table], observed[:, [*(t+2*j for j, t in enumerate(times)), 9]])
    return observed.reshape(40, 2, 2, 8, 10)


def paired(f, d, a):
    for key in ('white', 'seed', 'hom', 'polarity', 'width', 'keep', 'flip', 'jitter'):
        same(f[key], d[key])
    ids = {}
    array = np.concatenate([columns(raw, ids, a) for raw in (f, d)], 3)
    for i, rig, mode in product(range(40), range(2), range(2)):
        bank = tuple(canonical(col) for col in array[i, rig, mode].T.tolist())
        for tag in 'NW':
            sample = d['entry' if tag == 'N' else 'stop']
            equal = np.array_equal(f['entry'][i, rig], sample[i, rig])
            prefix = (0,)*8+(int(not equal),)*8
            yield i, tag, equal, analyze((prefix, *bank))


def save_table(rows):
    body = io.StringIO()
    writer = csv.DictWriter(body, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    dest = HERE/'trees.csv'
    content = body.getvalue().encode('utf8')
    if not dest.exists():
        with dest.open('xb') as f:
            f.write(content)
    assert dest.read_bytes() == content


def main(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    files = json.loads((HERE/'bound.json').read_bytes())
    for name, h in files.items():
        assert digest(REPO/name) == h
    design = load(HERE/'design.npz')
    counts = defaultdict(Counter)
    for j, suffix in product(range(10), ['', 'T']):
        f, d = (load(HERE/f'{kind}{suffix}_{j:02d}_raw.npz') for kind in 'FD')
        for k in design:
            same(design[k][40*j:40*j+40], f[k])
        for a, arm in enumerate('RM'):
            for i, tag, equal, (best, fixed, shared, late, forced) in paired(f, d, a):
                counter = counts[(arm, tag, j*40+i)]
                counter.update(cells=1, pairs=8, optimal=best, fixed=min(fixed),
                        same_entry=int(equal), same_prefix=int(shared), same_late=int(late),
                        failed_certificate=int(not forced), nonstandard_static=int(fixed != COST),
                        no_miss=int(best == 0), single_miss=int(best == 1), more=int(best > 1))
        print('PAUSE_TREES', j, suffix or 'normal', flush=True)
    rows, summary = [], {}
    for arm, panel in product('RM', 'NW'):
        for i in range(400):
            info = counts[arm, panel, i]
            assert info['cells'] == 8
            rows.append(dict(arm=arm, panel=panel, group=i, seed=int(design['seed'][i]),
                             released=int(design['keep'][i]), **info))
        for everyone in [True, False]:
            group = [counts[arm, panel, i] for i in range(400) if everyone or design['keep'][i]]
            summary[arm+panel+('_all' if everyone else '_released')] = {
                k:sum(v[k] for v in group) for k in group[0]}
    save_table(rows)
    key = summary['MW_all']
    result = dict(lock=lock, table=digest(HERE/'trees.csv'), static_counts=COST, groups=400,
                  all_single=key['single_miss'] == key['cells'], cells=summary)
    dump(HERE/'trees.json', result)
    print('PAUSE_PROOF', json.dumps(summary['MW_released']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', required=True)
    main(parser.parse_args().lock)
