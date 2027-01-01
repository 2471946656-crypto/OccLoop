"""Descriptive decompositions of sealed decisions. No fitting or new significance tests."""
import argparse
from collections import Counter
from itertools import product
import numpy as np

from b4518_core import load, dump, same
from b4519_witness import true_link
from b4519c_design import CASE, ROWS, HERE, SHARDS, LAWS, ARMS, HEADS, CLOCKS, verify, paths
from b4519c_score import table, TYPES, PART

I, R, MODE, ARM, LEFT, RIGHT, WORLD = CASE


def direction(raw, out, law, block, counts, route, strata, stats):
    y = true_link(raw, out, ROWS)
    use = raw['keep'][I]
    phase = int(law[0] != 'F')
    clocks = out['timings']
    old, target = clocks[:, 2], clocks[:, 5]
    stats['all'] += len(I)
    stats['I_vs_Z'] += int((old != clocks[:, 3]).sum())
    stats['released'] += int(use.sum())
    stats['released_I_vs_Z'] += int((use & (old != clocks[:, 3])).sum())
    active = 3*phase
    double = (LEFT == active) & (RIGHT == active)
    error = np.concatenate([out['extra'][:, :, [2, 7]], out['added']], 2) != y[:, None, None]
    # A double fault in the only discriminating pair is common to a matched
    # pair of opposite worlds. Count real mistakes there and everywhere else.
    for col, c in enumerate(clocks.T):
        single = c != phase
        fail = error[ROWS, c]
        irrev = single & double
        if irrev.any():
            same((irrev & use).sum(), 2*fail[irrev & use].sum(0)[0])
            assert ((irrev & use).sum() == 2*fail[irrev & use].sum(0)).all()
        for tag, layer in [('two', ~single), ('one_both_bad', irrev),
                           ('one_other', single & ~double)]:
            pick = layer & use
            counts[law[0], col, tag] += np.r_[pick.sum(), fail[pick].sum(0)]
    for a, b in product((0, 1), repeat=2):
        selected = use & (old == a) & (target == b)
        for h in (0, 1):
            subset = selected & (double == h)
            p, q = error[subset, a], error[subset, b]
            route[law[0], a, b, h] += np.r_[subset.sum(), (p & ~q).sum(0),
                                                (~p & q).sum(0), (p & q).sum(0)]
    single = out['layer'][ROWS, old] == 1
    v, net, d, mix = error[ROWS, old].T
    same(mix, np.where(single, net, v))
    for a, label in enumerate(ARMS[block]):
        for subtype in (0, 1, 2):
            # This split uses the true stage and window only in offline analysis.
            pos = (LEFT == active).astype(int)+(RIGHT == active)
            chosen = use & (ARM == a) & single & (pos == subtype)
            vals = [chosen, chosen & (old == phase), chosen & v, chosen & net, chosen & d,
                    chosen & v & ~net, chosen & net & ~v, chosen & v & ~d,
                    chosen & d & ~v, chosen & (d != net)]
            strata[label, subtype] += np.array([t.sum() for t in vals])


def reweight(g):
    rows = []
    losses = g['loss'][g['keep']].sum((0, 1, 3))
    assert losses.shape == (4, 6, 18)
    for i, tag in enumerate(CLOCKS):
        if tag == 'Z':
            continue
        for head in PART:
            oo, pp, op, po = losses[:, i, HEADS.index(head)]
            assert all(v % 20 == 0 for v in (oo, pp, op, po))
            for j in range(11):
                # Probability of O is j / 10 on each eye, independently.
                n = j*j*oo+(10-j)**2*pp+j*(10-j)*(op+po)
                rows.append(dict(clock=tag, reader=head, opposite_pct=10*j, n=82944,
                                 expected_wrong=n/2000, expected_pct=n/20/82944))
                if j == 5:
                    assert n == 25*losses[:, i, HEADS.index(head)].sum()
    table('sensitivity', rows)


def availability(raw, out, result):
    y = true_link(raw, out, ROWS)
    for k in range(6):
        act = out['timings'][:, k]
        ix = ROWS, act
        native = out['native'][ix]
        ok = np.isin(native, [1, 2, 3])
        reply = ((MODE != 0) & (raw['flip'][I] == 1+out['address'][ix])).astype(int)
        pred = out['policies'][ix]
        changes = pred[:, 0, 0] != pred[:, 0, 1]
        g = (19*(pred[ROWS, 0, reply] != y)+(pred[ROWS, 0, 1-reply] != y))
        others = np.column_stack([pred[:, [1, 6], 0], out['extra'][ix][:, [1, 2, 7]]])
        loss = np.column_stack([g, 20*(others != y[:, None])])
        for gate in (0, 1):
            keep = raw['keep'][I] & (ok == gate)
            if not gate:
                same(loss[keep, 0], loss[keep, 2])
                same(loss[keep, 1], loss[keep, 2])
            inconsistent = keep & ok & ((native & (1 << y.astype(int))) == 0)
            result[k, gate] += np.r_[keep.sum(), changes[keep].sum(), inconsistent.sum(),
                                      loss[keep].sum(0)]


def verify_availability(g, result):
    baseline = g['loss'][g['keep']].sum((0, 1, 2, 3))
    records = []
    for k, t in enumerate(CLOCKS):
        same((result[k, 0]+result[k, 1])[3:], baseline[k, [0, 1, 6, 9, 10, 15]])
        same(result[k, 0][0], g['fallback'][g['keep']][..., k].sum())
        for flag, label in enumerate(['fallback_T2', 'native']):
            values = result[k, flag]
            records.append(dict(clock=t, branch=label, n=values[0], G_uses_bit=values[1],
                                fused_would_exclude=values[2], **dict(zip(
                                ['G20', 'B20', 'T2_20', 'M6_20', 'V20', 'Rnet20'],
                                values[3:], strict=True))))
    table('baseline', records)


def main(lock):
    verify(lock)
    g = load(HERE/'groups.npz')
    counts = {p:np.zeros(5, 'i8') for p in product('FLR', range(6),
                                                ['two', 'one_both_bad', 'one_other'])}
    route = {p:np.zeros(13, 'i8') for p in product('FLR', range(2), range(2), range(2))}
    strata = {p:np.zeros(10, 'i8') for p in product(TYPES, range(3))}
    stats = Counter()
    legacy = {p:np.zeros(9, 'i8') for p in product(range(6), range(2))}
    for j, law in product(range(SHARDS), LAWS):
        src, *dest = paths(law, j)
        raw = load(src)
        for b, out in enumerate(dest):
            data = load(out)
            availability(raw, data, legacy)
            direction(raw, data, law, b, counts, route, strata, stats)
    verify_availability(g, legacy)
    totals = g['loss'][g['keep']].sum((0, 1, 2, 3))
    for k in range(6):
        now = sum(v for (letter, j, tag), v in counts.items() if j == k)
        assert now[0] == 331776
        same(20*now[1:], totals[k, [10, 15, 16, 17]])
        risky = sum(v[0] for (letter, j, tag), v in counts.items() if j == k and tag == 'one_both_bad')
        same(risky, g['bounds'][g['keep']][:, :, k, 4].sum())
    changes = sum(route.values())
    assert changes[0] == 331776
    same((changes[1:5]-changes[5:9])*20, (totals[2]-totals[5])[[10, 15, 16, 17]])
    same((sum(strata.values())[2]-sum(strata.values())[3])*20, totals[2, 10]-totals[2, 17])
    names = [h+'_'+s for s in ('saved', 'lost', 'both_wrong') for h in PART]
    table('route', [dict(motion=f, I=CLOCKS[a], A6=CLOCKS[b], both_near_fault=h, n=v[0],
                         **dict(zip(names, v[1:], strict=True))) for (f, a, b, h), v in route.items()])
    table('evidence', [dict(motion=f, clock=CLOCKS[k], evidence=t, n=v[0],
                            **dict(zip(PART, v[1:], strict=True))) for (f, k, t), v in counts.items()])
    fields = ['n', 'actually_two', 'V', 'Rnet', 'D', 'Rnet_saved', 'Rnet_lost',
              'D_saved', 'D_lost', 'D_diff_Rnet']
    table('single', [dict(arm=a, near_faults=k, **dict(zip(fields, v, strict=True)))
                     for (a, k), v in strata.items()])
    reweight(g)
    dump(HERE/'diagnostic.json', dict(lock=lock, **stats))
    print('TRUST_DIAGNOSIS', dict(stats), changes.tolist())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
