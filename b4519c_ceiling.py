"""Post-score, finite-sample timing limits for fixed readers. Never an online selection rule.

Group exact six-pair prefixes across worlds, fault sources, windows and even laws.
An oracle is told every row's losses after observing both schedules. It can use
them only to choose a common time within a prefix. Contrast this with a second
oracle that may choose independently for each row, even on identical prefixes.
"""
import argparse
from itertools import product
import numpy as np

from b4518_core import load, same
from b4519_witness import true_link
from b4519c_design import HERE, SHARDS, CASE, ROWS, LAWS, HEADS, CLOCKS, paths, verify
from b4519c_score import table

I, RIG, MODE, ARM, LEFT, RIGHT, WORLD = CASE
OBSERVED = [2, 4, 5]
METHODS = ['V', 'Rnet', 'Mix', 'M6']
BREAKS = ['single_two_faults', 'single_else', 'conflict_same', 'conflict_different', 'other']
DETAIL = ['n', 'V_wrong', 'other_time_correct', 'other_time_still_wrong',
          'M6_correct', 'Rnet_correct', 'neither_correct',
          'in_better_prefix', 'in_tied_prefix', 'in_worse_prefix']


def decode(raw, out, law, pool):
    """Use actual left and right byte streams, with no hash approximations."""
    use = raw['keep'][I]
    planes = out['key'][out['lookup'][0, :, 0]]
    same(planes, out['key'][out['lookup'][1, :, 0]])
    endpoints = np.r_[0, raw['counts'].ravel().cumsum(dtype='i8')]
    codes = []
    for eye in (0, 1):
        ids, idx = np.unique(2*planes[:, eye]+eye, return_inverse=True)
        symbols = []
        for row in ids:
            a, b = endpoints[row:row+2]
            value = raw['index'][a:b].tobytes(), raw['pixels'][a:b].tobytes()
            symbols.append(pool.setdefault(value, len(pool)))
        codes.append(np.array(symbols)[idx.ravel()])
    y = true_link(raw, out, ROWS)
    readers = np.concatenate([out['extra'][:, :, [2, 7]], out['added'][:, :, 1:2],
                              out['extra'][:, :, 1:2]], -1)
    wrong = readers != y[:, None, None]
    clock = out['timings'][:, OBSERVED]
    k = clock[:, -1]
    phase = int(law[0] != 'F')
    double = (LEFT == 3*phase) & (RIGHT == 3*phase)
    conflict = out['layer'][ROWS, k] == 2
    near = out['each'][out['lookup'][0, :, 2*phase]]
    point = out['tail'][out['lookup'][0, :, 3]] if phase else out['prefix'][I, RIG, 4]
    def line(p):
        v = p[..., 1, :]-p[..., 0, :]
        return v[..., 0]+1j*v[..., 1]
    direction = np.angle((line(near)/line(point)[:, None])**2)
    concordant = direction.prod(1) > 0
    # Classify a single pair by the actual motion and a conflict by the
    # recorded decisions. The latter two categories concern true two-pair cases.
    groups = np.select([(k != phase) & double, k != phase, conflict & concordant,
                        conflict], [0, 1, 2, 3], default=4)
    key = np.column_stack([I, RIG, MODE, *codes])
    return [a[use] for a in (key, clock, wrong, groups, np.full(len(I), 'FLR'.index(law[0])))]


def bounds(items, j, suffix, corpus, profiles):
    start, clock, wrong, category, branch = [np.concatenate(x) for x in zip(*items, strict=True)]
    n = len(start)
    assert n == 36*2*2*4*16*2*3
    selected = wrong[np.arange(n)[:, None], clock]
    extra = {}
    for reveal in (True, False):
        key = np.column_stack([start, branch]) if reveal else start
        _, first, code = np.unique(key, axis=0, return_index=True, return_inverse=True)
        code = code.ravel()
        same(clock, clock[first][code])
        costs = np.zeros((len(first), 2, len(METHODS)), 'i8')
        np.add.at(costs, code, wrong)
        # Second implementation: sort groups into runs and reduce.
        order = np.argsort(code)
        begin = np.r_[0, np.flatnonzero(np.diff(code[order]))+1]
        same(costs, np.add.reduceat(wrong[order].astype('i8'), begin, axis=0))
        extra[reveal] = len(first), costs.min(1).sum(0)
    lo, hi = wrong.all(1).sum(0), extra[False][1]
    assert (lo <= extra[True][1]).all() and (extra[True][1] <= hi).all()
    assert (hi <= selected.sum(0)).all()
    for h, method in enumerate(METHODS):
        corpus.append(dict(shard=j, imaging=suffix or 'normal', reader=method, n=n,
                           prefixes=extra[False][0], law_prefixes=extra[True][0],
                           both_wrong=lo[h], per_law_prefix=extra[True][1][h], per_prefix=hi[h],
                           I=selected[:, 0, h].sum(), D6=selected[:, 1, h].sum(),
                           A6=selected[:, 2, h].sum()))
    chosen = clock[:, -1]
    save = costs[code, chosen, 0]-costs[code, 1-chosen, 0]
    failed = selected[:, -1, 0]
    other = wrong[np.arange(n), 1-chosen, 0]
    net = selected[:, -1, 1]
    geom = selected[:, -1, 3]
    for t, label in enumerate(BREAKS):
        for law, head in enumerate('FLR'):
            subset = (category == t) & (branch == law)
            lost = subset & failed
            columns = [subset, lost, lost & ~other, lost & other, lost & ~geom, lost & ~net,
                       lost & net & geom, lost & (save > 0), lost & (save == 0), lost & (save < 0)]
            profiles[t, law] += np.array([a.sum() for a in columns])


def main(lock):
    verify(lock)
    data = load(HERE/'groups.npz')
    profiles = np.zeros((5, 3, len(DETAIL)), 'i8')
    corpus = []
    for j, suffix in product(range(SHARDS), ('', 'T')):
        pool, items, static = {}, [], {}
        for law in 'FLR':
            name = law+suffix
            source, *files = paths(name, j)
            raw = load(source)
            for k in ['white', 'entry', 'hom', 'width', 'polarity', 'flip', 'seed', 'keep']:
                same(raw[k], static.setdefault(k, raw[k]))
            for file in files:
                items.append(decode(raw, load(file), name, pool))
        bounds(items, j, suffix, corpus, profiles)
    loss = data['loss'][data['keep']].sum((0, 1, 2, 3))
    for h in METHODS:
        for k in OBSERVED:
            total = sum(v[CLOCKS[k]] for v in corpus if v['reader'] == h)
            assert total*20 == loss[k, HEADS.index(h)]
    assert profiles[:, :, 0].sum() == 331776
    assert 20*profiles[:, :, 1].sum() == loss[5, HEADS.index('V')]
    same(profiles[:, :, 1], profiles[:, :, 2:4].sum(2))
    same(profiles[:, :, 1], profiles[:, :, 7:].sum(2))
    table('ceiling', corpus)
    rows = [dict(case=label, motion=law, **dict(zip(DETAIL, profiles[k, j], strict=True)))
            for k, label in enumerate(BREAKS) for j, law in enumerate('FLR')]
    table('conflicts', rows)
    print('TRUST_OFFLINE', profiles.sum(1).tolist())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
