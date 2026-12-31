"""Post hoc diagnostics on frozen answers, without fitting or changing a decision.

Tabulate how often J and E would need correction on exactly the same packets.
Inspect uncalibrated, pre-guard margins, separate from release and exclusion.
"""
import argparse
from collections import Counter, defaultdict
from itertools import product
import numpy as np

from b4518_core import load, same
from b4518d_score import bank, table
from b4518d_eyes import HERE, SHAPE, CLOCKS, READERS


def answer(raw, pred, i, r, w):
    start = pred['prefix'][i, r, 4]
    final = pred['tail'][pred['lookup'][0, :, -1]]
    same(final, pred['tail'][pred['lookup'][1, :, -1]])
    observed = np.stack([start, final], 1)
    expected = raw['actual'][i, w][:, [4, 10]]
    correct = ((observed-expected)**2).sum((2, 3))
    mixed = ((observed-expected[:, :, ::-1])**2).sum((2, 3))
    assert not (correct == mixed).any()
    return np.logical_xor.reduce(correct > mixed, axis=1)


def overlap(truth, neural, analytic, baseline, tab):
    j, e, k = (truth != q for q in [neural, analytic, baseline])
    tab.update(n=len(j), both_right=int((~j & ~e).sum()), both_wrong=int((j & e).sum()),
               J_wrong_E_right=int((j & ~e).sum()), J_right_E_wrong=int((~j & e).sum()),
               K_wrong_J_right=int((k & ~j).sum()), K_right_J_wrong=int((~k & j).sum()),
               K_wrong=int(k.sum()), J_wrong=int(j.sum()), E_wrong=int(e.sum()))


def confidence(scores, missed, tab):
    # Raw logits are only model outputs, with no empirical probability guarantee.
    # The predicted class probability is the larger of the two sigmoid branches.
    p = 1/(1+np.exp(-np.abs(scores)))
    assert np.isfinite(p).all() and p.min() >= .5
    high = p >= .95
    correct = (~missed).astype(float)
    tab.update(n=len(missed), wrong=int(missed.sum()), high=int(high.sum()),
               high_wrong=int((high & missed).sum()), brier=float(((p-correct)**2).sum()),
               correct_mass=float(p.sum()), nll=float(np.logaddexp(0., np.where(missed, 1., -1.)*abs(scores)).sum()))


def main(lock):
    bank(lock)
    group = load(HERE/'groups.npz')
    i, r, _, a, l, h, w = np.indices(SHAPE).reshape(7, -1)
    row = np.arange(len(i))
    counts, conf = defaultdict(Counter), defaultdict(Counter)
    for part, law in product(range(10), ['F', 'D', 'FT', 'DT']):
        raw, pred = (load(HERE/f'{law}_{part:02d}_{tag}.npz') for tag in ('raw', 'out'))
        ids = answer(raw, pred, i, r, w)
        assert (ids[::2] != ids[1::2]).all()
        for c, clock in enumerate(CLOCKS):
            mode = pred['choice'][:, c]
            picks = pred['policies'][row, mode, :, 0]
            same(picks[:, 1:], pred['policies'][row, mode, 1:, 1])
            for ai, pi in product(range(2), repeat=2):
                take = raw['keep'][i] & (a == ai) & ((l != h) == pi)
                key = 'RM'[ai], 'SA'[pi], clock
                # F receives the second informative shot with 014, D with 034.
                ideal = int(law.startswith('D'))
                for slate in [-1, 0, 1]:
                    subset = take if slate < 0 else take & (mode == slate)
                    kind = 'all' if slate < 0 else law[0]+['014', '034'][slate]
                    baseline = picks[subset]
                    overlap(ids[subset], baseline[:, 4], baseline[:, 7], baseline[:, 3],
                            counts[key+(kind,)])
                    if slate >= 0:
                        counts[key+(kind,)]['two_times'] += int(subset.sum())*int(slate == ideal)
                if clock != 'U':
                    continue
                for j, head in enumerate(('H', 'K', 'J')):
                    rows = row[take]
                    scores = pred['margins'][rows, mode[take], j]
                    raw_vote = pred['raw'][rows, mode[take], 2+j, 0]
                    confidence(scores, raw_vote != ids[take], conf[key+(head,)])
    results = []
    for a, p, c in product('RM', 'SA', CLOCKS):
        key = a, p, c
        total = counts[key+('all',)]
        take = group['keep'], 'RM'.index(a), 'SA'.index(p), CLOCKS.index(c)
        for q in ('K', 'J', 'E'):
            assert total[q+'_wrong']*20 == group['loss'][take+(READERS.index(q),)].sum()
        parts = [counts[key+(s,)] for s in ('F014', 'F034', 'D014', 'D034')]
        for k, value in total.items():
            assert value == sum(t[k] for t in parts)
        total['two_times'] = sum(t['two_times'] for t in parts)
        for s in ['all', 'F014', 'F034', 'D014', 'D034']:
            d = counts[key+(s,)]
            assert d['both_wrong']+d['J_wrong_E_right'] == d['J_wrong']
            assert d['both_wrong']+d['J_right_E_wrong'] == d['E_wrong']
            assert d['both_right']+d['both_wrong']+d['J_wrong_E_right']+d['J_right_E_wrong'] == d['n']
            assert d['K_wrong']-d['J_wrong'] == d['K_wrong_J_right']-d['K_right_J_wrong']
            results.append(dict(arm=a, panel=p, clock=c, subset=s, **d))
    table('overlap.csv', results)
    rows = []
    for (a, p, c, head), d in conf.items():
        n = d['n']
        rows.append(dict(arm=a, panel=p, clock=c, reader=head, n=n,
                         raw_wrong=d['wrong'], high=d['high'], high_wrong=d['high_wrong'],
                         mean_confidence=d['correct_mass']/n, accuracy=1-d['wrong']/n,
                         brier=d['brier']/n, nll=d['nll']/n))
    table('confidence.csv', rows)
    print('DUAL_OVERLAP', len(results), len(rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
