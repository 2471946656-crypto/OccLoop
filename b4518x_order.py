"""Exploratory threshold-free diagnostics of already frozen Q streams.

No training, threshold search, alternate schedule or change to the roster.
Binary labels refer to exact mixtures in the finite simulator only.
"""
import argparse
import csv
from itertools import product
import json
import numpy as np
from b4518_core import REPO, LAWS, digest, dump, load, same
from b4518d_score import symbols
from b4518x_design import HERE, SHAPE, CLOCKS, paths, ledger
from b4518x_score import table


def ranks(positive, score):
    """Twice the concordant count, with ties receiving one unit, plus denominator."""
    assert positive.dtype.kind == 'b' and score.shape == positive.shape
    assert score.ndim == 1 and np.isfinite(score).all()
    pos = score[positive]
    neg = np.sort(score[~positive])
    twice = sum(int(np.searchsorted(neg, pos, side).sum()) for side in ('left', 'right'))
    denom = 2*len(pos)*len(neg)
    # Independent calculation based on the pooled midranks of positives.
    _, inv, size = np.unique(score, return_inverse=True, return_counts=True)
    rank2 = 2*size.cumsum()-size+1
    check = int(rank2[inv.ravel()[positive]].sum())-len(pos)*(len(pos)+1)
    assert check == twice and 0 <= twice <= denom and denom > 0
    return twice, denom


def ambiguity(context, w):
    groups, idx = np.unique(context, axis=0, return_inverse=True)
    idx = idx.ravel()
    pop = np.bincount(2*idx+w, minlength=2*len(groups)).reshape(-1, 2)
    return pop[idx].min(1) > 0, pop[idx, 0] == pop[idx, 1]


def scores(raw, out, j, name):
    i, rig, mode, _, left, right, w = np.indices(SHAPE).reshape(7, -1)
    use = raw['keep'][i]
    split = left != right
    take = out['choice'][:, 6]
    ids = np.arange(len(i)), take
    ix = out['lookup'][take, np.arange(len(i))]
    # The only risk signals: signed outputs, template costs, and acquired centres.
    energy = out['energy'][ids][:, 2]
    e = np.abs(energy[:, ::2].min(1)-energy[:, 1::2].min(1))
    h, k, f = np.abs(out['margins'][ids]).T
    pos = out['each'][ix[:, :3]]
    y = pos[..., 1, :]-pos[..., 0, :]
    orient = np.arctan2(y[..., 1], y[..., 0])
    acute = np.rad2deg(np.arcsin(np.clip(np.abs(np.sin(orient[:, :, 0]-orient[:, :, 1])), 0., 1.)))
    second = np.sort(acute, 1)[:, 1]
    # Evaluation only. World indexes need not equal endpoint labels, but are
    # oppositely labelled within each cell, so class multiplicities are valid.
    exact = symbols(raw)[out['key'][ix], np.arange(2)].reshape(len(i), -1)
    context = np.column_stack([i, rig, mode, take, exact])
    both, flat = ambiguity(np.column_stack([context, split]), w)
    pooled, eq = ambiguity(context, w)
    vals = dict(group=i+40*j, motion=np.full(len(i), LAWS.index(name)), split=split,
                mixed=both, balanced=flat, joint=pooled, joint_eq=eq, H=-h, K=-k, J=-f, E=-e,
                second=second, acute=acute, late=take, low=f < np.log(19.))
    return {key:x[use] for key, x in vals.items()}


def part(data, mask, label, name, cls):
    group = data['group'][mask]
    order = np.argsort(group, kind='stable')
    total = len(order)
    by = order.reshape(360, -1)
    same(group[by], np.broadcast_to(np.unique(group)[:, None], by.shape))
    n = int(label[mask].sum())
    out = []
    for tag in ['H', 'K', 'J', 'E', 'second']:
        value, truth = data[tag][mask], label[mask]
        num, den = ranks(truth, value)
        inner = [ranks(truth[s], value[s]) for s in by]
        a, b = (sum(x) for x in zip(*inner, strict=True))
        out.append(dict(panel=name, target=cls, score=tag, n=total, positive=n,
                        wins2=num, pairs2=den, auc=num/den,
                        same_group_wins2=a, same_group_pairs2=b, same_group_auc=a/b))
    return out


def aggregate_costs():
    # A sensitivity calculation on the existing high-score threshold.
    core = load(HERE/'groups.npz')
    key = core['keep']
    same(core['dual'][key], core['n'][key])
    same(core['raw_wrong'][key, ..., 2]*20, core['loss'][key, ..., 4])
    with (HERE/'confidence.csv').open(encoding='utf8', newline='') as f:
        scores = {(row['panel'], row['clock']):row for row in csv.DictReader(f) if row['reader'] == 'J'}
    rows = []
    for j, name in enumerate(CLOCKS):
        count = core['n'][key, :, j].sum(0)
        wrong = core['raw_wrong'][key, :, j, 2].sum(0)
        high = core['high'][key, :, j, 2].sum(0)
        errors = core['high_wrong'][key, :, j, 2].sum(0)
        for feature, value in [('n', count), ('high', high), ('raw_wrong', wrong), ('high_wrong', errors)]:
            same(value, np.array([int(scores[p, name][feature]) for p in 'SA']))
        assert int(count.sum()) == 184320
        rows.append(dict(clock=name, n=int(count.sum()), wrong=int(wrong.sum()),
                         S_high_wrong=int(errors[0]), A_high_wrong=int(errors[1]),
                         high=int(high.sum()), high_wrong=int(errors.sum()),
                         cost2=int(wrong.sum()+errors.sum())))
    return rows


def main(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    assert ledger() == json.loads((HERE/'bound.json').read_bytes())
    pieces = []
    for j, name in product(range(10), LAWS):
        raw, out = (load(f) for f in paths(name, j))
        pieces.append(scores(raw, out, j, name))
    data = {k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]}
    with (HERE/'warnings.csv').open(encoding='utf8', newline='') as f:
        old = {(row['panel'], row['flag']):row for row in csv.DictReader(f) if row['law'] == 'all'}
    with (HERE/'partition.csv').open(encoding='utf8', newline='') as f:
        combined = [row for row in csv.DictReader(f) if row['clock'] == 'Q']
    rows, fixed = [], []
    for name in ('S', 'A', 'joint'):
        joint = name == 'joint'
        mask = np.ones(len(data['split']), bool) if joint else data['split'] == (name == 'A')
        mixed = data['joint'] if joint else data['mixed']
        balanced = data['joint_eq'] if joint else data['balanced']
        if joint:
            assert sum(int(r['hidden_mixed']) for r in combined) == mixed.sum()
            assert sum(int(r['hidden_balanced']) for r in combined) == balanced.sum()
        for tag, signal in [('twice', data['second'] > 45), ('low_J', data['low'])]:
            row = dict(panel=name, flag=tag)
            for key, case in [('n', mask), ('mixed', mask & mixed), ('balanced', mask & balanced)]:
                row[key] = int(case.sum())
                row[key+'_alert'] = int((case & signal).sum())
                if not joint:
                    for column in [key, key+'_alert']:
                        assert row[column] == int(old[name, tag][column])
            fixed.append(row)
        rows.extend(part(data, mask, mixed, name, 'mixed'))
        rows.extend(part(data, mask, balanced, name, 'balanced'))
    angular = []
    for j, name in enumerate(LAWS):
        select = (data['motion'] == j) & data['split'] & data['balanced']
        assert select.any()
        early = name.startswith('F')
        late = data['late'][select]
        for slot in range(3):
            for use in (0, 1):
                vals = data['acute'][select, slot][late == use]
                if not len(vals):
                    continue
                t = [.375, [0.75, 1.25][use], 1.625][slot]
                angular.append(dict(law=name, clock=['014', '034'][use], time=t,
                    key=int(t in ((.375, .75) if early else (1.25, 1.625))),
                    n=len(vals), over45=int((vals > 45).sum()),
                    minimum=float(vals.min()), median=float(np.median(vals)), maximum=float(vals.max())))
    table('angles.csv', angular)
    table('penalty.csv', aggregate_costs())
    table('ordering.csv', rows)
    table('joint_alerts.csv', fixed)
    dump(HERE/'ordering.json', dict(lock=lock, code=digest(REPO/'b4518x_order.py'),
         files={f:digest(HERE/f) for f in ['ordering.csv', 'angles.csv', 'joint_alerts.csv', 'penalty.csv']}))
    print('ORDERING_CHECK', len(rows), len(fixed), len(angular))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', required=True)
    main(parser.parse_args().lock)
