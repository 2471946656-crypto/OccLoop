"""Post-score information limits, for fixed readers. No action table is exported.

An optimistic lower bound on expected errors on this exact empirical distribution:
give an analyst all labels, require a single action for each identical prefix,
then add up the cheaper of the two aggregate costs in each class.
"""
import argparse
import numpy as np
from b4518_core import load, same
from b4519_check import symbols
from b4519_witness import true_link
from b4519e_design import verify, paths, model, HERE, ROWS, CASE, LAWS, HEADS, CLOCKS
from b4519e_score import table

I, R, M, A, L, H, W = CASE
S, Z = CLOCKS.index('Shield'), CLOCKS.index('Z')
NAMES = ['Fixed', 'Joint']


def group(prefix):
    _, first, code = np.unique(prefix, axis=0, return_inverse=True, return_index=True)
    return first, code.ravel()


def raw_rows(raw, file, token, prefix, ordinal, threshold):
    out = load(file)
    allowed = raw['keep'][I]
    y = true_link(raw, out, ROWS)
    ids = out['key'][out['lookup'][:, :, 0]]
    same(ids[0], ids[1])
    sixth = token[ids[0], [0, 1]]
    visible = np.column_stack([raw['seed'][I], prefix[I, R], sixth])
    bit = (M[:, None] == 1) & (raw['flip'][I, None] == out['address']+1)
    ans = out['joint'][:, :, [1, 8]]
    wrong = ans != y[:, None, None, None]
    a = np.where(bit[..., None], wrong[..., 1], wrong[..., 0])
    b = np.where(bit[..., None], wrong[..., 0], wrong[..., 1])
    costs = 19*a+b
    clocks = np.column_stack([out['timings'], out['added_times']])
    layer = out['residual']
    gate = (layer[:, 0] >= threshold*1000) & (layer[:, 2] <= 120000)
    state = np.column_stack([clocks[:, Z], out['cell'], gate])
    good = ((L != 0) & (H != 0))
    positive = raw['parameters'][I, 3]*(1-2*W) > 0.
    flags = np.column_stack([np.full(len(I), ordinal), good, positive])
    return [v[allowed] for v in (visible, clocks, costs, layer, state, flags)]


def inputs(rule):
    headers = {}
    sets = []
    threshold = rule['selected']['Shield']['tau']
    for j in range(4):
        raws = [load(paths(k, j)[0]) for k in LAWS]
        tags = symbols(raws)
        entry = np.empty((40, 2), int)
        for group_id in range(40):
            header = (raws[0]['hom'][group_id].tobytes(), raws[0]['width'][group_id, :6].tobytes())
            assert header not in headers
            headers[header] = int(raws[0]['seed'][group_id])
            coded = {}
            for r in (0, 1):
                image = raws[0]['entry'][group_id, r].tobytes()
                entry[group_id, r] = coded.setdefault(image, len(coded))
        for t, (raw, token) in enumerate(zip(raws, tags, strict=True)):
            for field in ['white', 'entry', 'hom', 'width', 'polarity', 'keep', 'seed']:
                same(raw[field], raws[0][field])
            for f in paths(LAWS[t], j)[1:]:
                sets.append(raw_rows(raw, f, token, entry, t, threshold))
    return [np.concatenate(x) for x in zip(*sets, strict=True)]


def charged(code, value):
    return np.bincount(code, weights=value).astype('i8')


def study(visible, clock, costs, layer, state, flags, stored):
    num, clean, positive = flags.T
    first, exact = group(visible)
    same(clock, clock[first][exact])
    same(layer, layer[first][exact])
    same(state, state[first][exact])
    matching = []
    for k in (0, 1):
        # All common positive K prefixes, both worlds, must have a counterpart
        # among the F positive-world clean prefixes. Compare multiplicity as well.
        right = (num == 6+k) & (clean != 0)
        left = (num == k) & (clean != 0) & (positive != 0)
        ids, mass = np.unique(exact[left], return_counts=True)
        ku, km = np.unique(exact[right], return_counts=True)
        same(ids, ku)
        same(2*mass, km)
        for field, take in [('F', left), ('K', right)]:
            for h, reader in enumerate(NAMES):
                values = costs[take, :, h].sum(0)
                matching.append(dict(short=k, motion=field, reader=reader, n=int(take.sum()),
                                     prefixes=len(ids), early20=values[0], late20=values[1],
                                     shield_early=(clock[take, S] == 0).sum(),
                                     a6_early=(clock[take, 5] == 0).sum()))
    table('coincidence', matching)
    views = [('Pixels', first, exact),
             ('Residuals', *group(np.column_stack([clock[:, Z], layer]))),
             ('DecisionState', *group(state))]
    w = np.where(num < 2, 3, 1)
    report = []
    for h, reader in enumerate(NAMES):
        early, late = costs[:, :, h].T*w
        act = clock[:, S]
        fixed = np.where(act, late, early)
        checked = stored['score'][stored['keep'], :, S, HEADS.index(reader)].sum(0)
        same(fixed.sum(), 3*checked[:2].sum()+checked[2:].sum())
        row_best = int(np.minimum(early, late).sum())
        prev = row_best
        for name, start, code in views:
            same(act, act[start][code])
            a, b = charged(code, early), charged(code, late)
            better_early = charged(code, np.maximum(0, late-early))
            better_late = charged(code, np.maximum(0, early-late))
            penalty = np.minimum(better_early, better_late)
            best = int(np.minimum(a, b).sum())
            assert row_best+penalty.sum() == best and prev <= best <= fixed.sum()
            prev = best
            f = charged(code, (num < 2)*(late-early))
            other = charged(code, (num >= 2)*(late-early))
            clash = ((f < 0) & (other > 0)) | ((f > 0) & (other < 0))
            chosen = act[start]
            regret_early = np.maximum(a-b, 0)[chosen == 0].sum()
            regret_late = np.maximum(b-a, 0)[chosen == 1].sum()
            assert regret_early+regret_late+best == fixed.sum()
            report.append(dict(reader=reader, partition=name, unit=60, classes=len(start),
                               mixed=((better_early > 0) & (better_late > 0)).sum(),
                               opposing_phases=clash.sum(), row_best=row_best, minimum=best,
                               shield=fixed.sum(), early_regret=regret_early, late_regret=regret_late))
    table('prefix', report)
    print('RISK_PREFIX', len(visible), len(first), len(report))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    args = ap.parse_args()
    verify(args.lock)
    study(*inputs(model()), load(HERE/'groups.npz'))
