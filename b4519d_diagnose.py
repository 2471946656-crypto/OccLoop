"""Descriptive checks on the public lock only. No fitting, selection or new tests."""
import argparse
from collections import defaultdict, Counter
from itertools import product
import numpy as np
from b4518_core import load, same
from b4519_witness import true_link
from b4519d_design import verify, HERE, paths, LAWS, SHARDS, CASE, ROWS, CLOCKS, HEADS
from b4519d_score import table


def aggregate(lock):
    verify(lock)
    g = load(HERE/'groups.npz')
    counters, changes, base, paired = (defaultdict(Counter) for _ in range(4))
    i, rig, m, arm, l, r, w = CASE
    for j, law in product(range(SHARDS), LAWS):
        src, *files = paths(law, j)
        raw = load(src)
        allow = raw['keep'][i]
        phase = int(law.startswith('D'))
        for block, file in enumerate(files):
            out = load(file)
            truth = true_link(raw, out, ROWS)
            timing = out['timings']
            bit = ((m[:, None] != 0) & (raw['flip'][i, None] == out['address']+1)).astype(int)
            current = timing[:, 5]
            prev = timing[:, 2]
            gate = out['layer'][ROWS, current]
            schedule = (ROWS, current)
            predictions = np.concatenate([out['policies'],
                np.repeat(np.concatenate([out['extra'], out['added']], 2)[..., None], 2, 3),
                out['joint']], 2)
            assert predictions.shape == (len(i), 2, 27, 2)
            wrong = predictions != truth[:, None, None, None]
            def read(value):
                return np.where(value[..., None] == 0, wrong[..., 0], wrong[..., 1])
            good = read(bit)
            flip = read(1-bit)
            loss = 19*good+flip
            a, b = loss[schedule], loss[ROWS, prev]
            layer = gate
            v, joint = a[:, 10], a[:, -1]
            same(v[layer != 2], joint[layer != 2])
            # Independently establish agreement of the two near signs.
            index = out['lookup'][current, ROWS]
            def complex_axis(p):
                d = np.diff(p, axis=-2)[..., 0, :]
                return d[..., 0]+1j*d[..., 1]
            before = complex_axis(out['prefix'][i, rig, 4])
            after = complex_axis(out['tail'][index[:, 3]])
            near = complex_axis(out['each'][index[ROWS, 2*current]])
            ref = np.where(current == 1, after, before)
            same_sign = np.prod(np.angle((near/ref[:, None])**2), 1) > 0
            double = (current != phase) & (l == 3*phase) & (r == 3*phase)
            name = np.where(gate == 2, np.where(same_sign, 'agree', 'oppose'),
                            np.choose(gate, ['disagree', 'single', 'conflict', 'other']))
            true = np.where(current == phase, 'both', np.where(double, 'double', 'once'))
            for tag in np.unique(name):
                for evidence in np.unique(true):
                    for short in [0, 1]:
                        keep = allow & (name == tag) & (raw['short'][i] == short) & (true == evidence)
                        if not keep.any():
                            continue
                        s = counters[str(tag), str(evidence), short, int('C' in law)]
                        s.update(n=int(keep.sum()), v20=v[keep].sum(), joint20=joint[keep].sum(),
                                 m820=a[keep, 18].sum(), rnet20=a[keep, 15].sum(),
                                 solo20=a[keep, 22].sum(), blind20=a[keep, 25].sum(),
                                 saved20=(v-joint)[keep].clip(min=0).sum(),
                                 lost20=(joint-v)[keep].clip(min=0).sum(),
                                 correct_bit=good[schedule][keep, -1].sum(),
                                 flipped_bit=flip[schedule][keep, -1].sum(),
                                 reply_matters=(good[schedule][keep, -1] != flip[schedule][keep, -1]).sum(),
                                 best_time20=loss[keep, :, -1].min(1).sum())
            switched = (prev != current) & allow
            for k in (0, 1):
                for hit in (0, 1):
                    use = switched & (current == k) & (((l == 3*phase) & (r == 3*phase)) == bool(hit))
                    s = changes[law[0], k, hit]
                    s['n'] += use.sum()
                    for h in ['Joint', 'V', 'G', 'B', 'Rnet', 'M8']:
                        t = HEADS.index(h)
                        s[h+'_I20'] += b[use, t].sum()
                        s[h+'_A620'] += a[use, t].sum()
                    s['I_witness20'] += 10*hit*(1-k != phase)*use.sum()
                    s['A6_witness20'] += 10*hit*(k != phase)*use.sum()
            for h in ('G', 'B', 'T2', 'M6', 'Rnet', 'M8', 'V', 'Fixed', 'Cap',
                      'Diag', 'Solo', 'NoRef', 'NoCo', 'Blind'):
                t = HEADS.index(h)
                for tag, rows in [('All', allow), ('Conflict', allow & (layer == 2))]:
                    s = paired[h, tag]
                    s['n'] += rows.sum()
                    for errors, weight in [(good[schedule], 19), (flip[schedule], 1)]:
                        yes, no = errors[:, t], errors[:, -1]
                        for key, take in [('saved20', yes & ~no), ('lost20', no & ~yes),
                                          ('both20', yes & no), ('neither20', ~yes & ~no)]:
                            s[key] += weight*(take & rows).sum()
            for t, clock in enumerate(CLOCKS):
                chosen = ROWS, timing[:, t]
                available = np.isin(out['native'][chosen], (1, 2, 3))
                counts = base[clock]
                counts['n'] += allow.sum()
                counts['fallback'] += (allow & ~available).sum()
                counts['late'] += timing[allow, t].sum()
                counts['query_true'] += bit[chosen][allow].sum()
                counts['same_as_I'] += ((timing[:, t] == prev) & allow).sum()
                counts['threshold_ties'] += (allow & (out['layer'][chosen] == 2)
                                              & (abs(out['ratio'][chosen][:, -1]) <= 1.e-8).any(1)).sum()
                for h in ('G', 'B'):
                    errors = loss[chosen][:, HEADS.index(h)]
                    counts[h+'_native20'] += errors[allow & available].sum()
                    counts[h+'_fallback20'] += errors[allow & ~available].sum()
    ref = g['loss'][g['keep']].sum((0, 1, 2, 3))
    for (h, tag), counts in paired.items():
        assert 20*counts['n'] == sum(v for k, v in counts.items() if k != 'n')
        if tag == 'All':
            assert counts['saved20']+counts['both20'] == ref[5, HEADS.index(h)]
            assert counts['lost20']+counts['both20'] == ref[5, -1]
    for t, clock in enumerate(CLOCKS):
        for h in ('G', 'B'):
            vals = base[clock]
            assert vals[h+'_native20']+vals[h+'_fallback20'] == ref[t, HEADS.index(h)]
    total = Counter()
    for values in changes.values():
        total.update(values)
    for h in ['Joint', 'V', 'G', 'B', 'Rnet', 'M8']:
        assert total[h+'_I20']-total[h+'_A620'] == ref[2, HEADS.index(h)]-ref[5, HEADS.index(h)]
    bound = g['bounds'][g['keep']].sum((0, 1))
    for t, name in [(2, 'I'), (5, 'A6')]:
        assert bound[t, 3]*2 >= bound[t, 4]
    assert total['I_witness20']-total['A6_witness20'] == 10*(bound[2, 4]-bound[5, 4])
    assert sum(v['joint20'] for v in counters.values()) == ref[5, -1]
    assert sum(v['v20'] for v in counters.values()) == ref[5, 10]
    table('diagnostic', [dict(near=x, evidence=y, short=z, common=c, **a)
                         for (x, y, z, c), a in sorted(counters.items())])
    table('transitions', [dict(phase=x, a6_late=y, double_window=z, **a)
                          for (x, y, z), a in sorted(changes.items())])
    table('head_pairs', [dict(reference=x, stratum=y, **a) for (x, y), a in paired.items()])
    table('baseline', [dict(clock=x, **a) for x, a in base.items()])
    print('JOINT_DIAGNOSTIC', len(counters), len(changes), len(paired), len(base))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    aggregate(ap.parse_args().lock)
