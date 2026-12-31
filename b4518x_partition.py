"""Post-registration diagnostics only. No fitting or model selection.

Count missed information and inspect the combined population in which the
receiver does not know whether both cameras failed together. The integer
identities are checked for every causal sixth-frame mapping before replay.
"""
import argparse
from collections import Counter
from itertools import product
import json
import numpy as np
from b4518_core import REPO, LAWS, digest, dump, load, same
from b4518d_score import symbols
from b4518x_score import table
from b4518x_design import HERE, CLOCKS, SHAPE, paths, ledger
from b4518x_warning import warning


def pair(w, left, right, tick, early):
    if early != (tick < 2):
        return np.zeros_like(w)
    return 2*(w ^ (left == tick))+(w ^ (right == tick))


def partition(left, right, w, early, choice):
    # One cell per 32 rows. Within each cell only the hidden assignments
    # and the world vary. Bit pairs denote the two apparent camera worlds.
    cells = len(w)//32
    g = np.repeat(np.arange(cells), 32)
    split = left != right
    a, b, d, e = (pair(w, left, right, t, early) for t in range(4))
    slot = 4*g+a
    same(np.bincount(slot, weights=choice, minlength=4*cells)[slot],
         np.bincount(slot, minlength=4*cells)[slot]*choice)
    label = choice*64+a*16+np.where(choice == 0, b, d)*4+e
    key = 128*g+label
    hist = np.bincount(key*4+split*2+w, minlength=cells*512).reshape(cells, 128, 2, 2)
    # Check that a strict majority in S never contradicts one in A.
    diff = hist[..., 0]-hist[..., 1]
    assert (diff[..., 0]*diff[..., 1] >= 0).all()
    lower = np.minimum(hist[..., 0], hist[..., 1]).sum(1)
    both = hist.sum(2)
    minimum = both.min(-1)
    same(minimum.sum(1), lower.sum(1))
    separate = hist.min(3).reshape(-1, 2)[key, split.astype(int)] > 0
    joint = minimum.ravel()[key] > 0
    assert (joint | ~separate).all()
    eq = both[..., 0].ravel()[key] == both[..., 1].ravel()[key]
    missed_pattern = (a == 1) | (a == 2)
    lost_f = (missed_pattern & (choice == 1)).reshape(-1, 32).sum(1)
    lost_d = ((choice == 0) & split & (not early)).reshape(-1, 32).sum(1)
    assert not (lost_f % 6).any() and not (lost_d % 24).any()
    missed, skipped = lost_f//6, lost_d//24
    assert (lower[:, 0] == 2).all()
    same(lower[:, 1], 2+2*missed+4*skipped)
    return key, lower, missed, skipped, separate, joint, eq


def exhaustive():
    l, r, w = np.indices((4, 4, 2)).reshape(3, -1)
    tests = 0
    for early in (True, False):
        a = pair(w, l, r, 0, early)
        for rule in product([0, 1], repeat=4 if early else 1):
            key, lower, miss, skip, base, joint, eq = partition(l, r, w, early, np.asarray(rule)[a])
            assert miss[0] == (rule[1]+rule[2] if early else 0)
            assert skip[0] == (0 if early else 1-rule[0])
            assert (joint | ~eq).all() and len(key) == 32
            tests += 1
    assert tests == 18
    return tests


def replay(raw, out, early, part, denom):
    i, r, m, _, left, right, w = np.indices(SHAPE).reshape(7, -1)
    g = (i*2+r)*2+m
    scan = raw['keep'][i]
    cells = np.repeat(raw['keep'], 4)
    exact = symbols(raw)
    rows = []
    for c, action in enumerate(out['choice'].T):
        key, lower, miss, skip, separate, mixed, equal = partition(left, right, w, early, action)
        # Verify the partition against all received bytes, including pairs
        # crossing S/A. Query position and both answers must coincide.
        pick = np.arange(len(i)), action
        idx = out['lookup'][action, np.arange(len(i))]
        seen = exact[out['key'][idx], np.arange(2)].reshape(len(i), -1)
        _, rec, inv = np.unique(np.column_stack([g, action, seen]), axis=0,
                                return_index=True, return_inverse=True)
        same(key, key[rec][inv.ravel()])
        assert len(rec) == len(np.unique(key))
        for x in (out['address'][pick], out['policies'][pick], out['mask'][pick]):
            same(x, x[rec][inv.ravel()])
        same(lower.reshape(40, 4, 2).sum(1)[raw['keep']].sum(0), part[:, c])
        same(np.array([(separate & scan & side).sum() for side in [left == right, left != right]]),
             denom[:, c])
        facts = Counter(cells=int(cells.sum()), n=int(scan.sum()),
                         missed_F_patterns=int(miss[cells].sum()), missed_D_cells=int(skip[cells].sum()),
                         unavoidable_S=int(lower[cells, 0].sum()), unavoidable_A=int(lower[cells, 1].sum()))
        flags = warning(out['each'][idx[:, :3]])
        for k, values in [('known_mixed', separate), ('hidden_mixed', mixed), ('hidden_balanced', equal),
                          ('new_mixed', mixed & ~separate), ('twice', flags),
                          ('twice_mixed', flags & mixed), ('twice_balanced', flags & equal)]:
            facts[k] = int((scan & values).sum())
        assert facts['known_mixed']+facts['new_mixed'] == facts['hidden_mixed']
        rows.append(facts)
    return rows


def main(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    assert ledger() == json.loads((HERE/'bound.json').read_bytes())
    checks = exhaustive()
    import csv
    with (HERE/'strata.csv').open(encoding='utf8', newline='') as f:
        lookup = {(int(x['shard']), x['law'], x['panel'], x['clock']):x for x in csv.DictReader(f)}
    group = load(HERE/'groups.npz')
    rows = []
    for law in LAWS:
        totals = [Counter() for _ in CLOCKS]
        for j in range(10):
            def field(name):
                return np.array([[int(lookup[j, law, p, c][name]) for c in CLOCKS] for p in 'SA'])
            raw, out = (load(f) for f in paths(law, j))
            data = replay(raw, out, law.startswith('F'), field('lower'), field('ambiguous'))
            for c, item in enumerate(data):
                totals[c].update(item)
        rows.extend(dict(law=law, clock=c, **counts) for c, counts in zip(CLOCKS, totals, strict=True))
        print('PARTITION', law, flush=True)
    for j, t in enumerate(CLOCKS):
        z = [item for item in rows if item['clock'] == t]
        assert len(z) == 4
        add = lambda key: sum(a[key] for a in z)
        same(group['lower'][group['keep'], :, j].sum(0), [add('unavoidable_S'), add('unavoidable_A')])
        assert add('n') == 184320 and add('cells') == 5760
    table('partition.csv', rows)
    dump(HERE/'partition.json', dict(lock=lock, mappings=checks, cells=400*4*4,
                                    joint_histograms=400*4*4*len(CLOCKS),
                                    source=digest(REPO/'b4518x_partition.py'),
                                    table=digest(HERE/'partition.csv')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', required=True)
    main(parser.parse_args().lock)
