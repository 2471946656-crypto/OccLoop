"""Descriptive gate/reader decomposition on fixed I histories. No optimization or new tests.

R and V exchange only their phase decision, then each uses its own unchanged
vote or network. Truth-routed rows are diagnostics unavailable to the receiver.
"""
import argparse
from itertools import product
import numpy as np
from b4518_core import load, save, dump, same
from b4518d_score import group_sum
from b4519_witness import true_link
from b4519b_design import CASE, ROWS, HERE, LAWS, SHARDS, parameters, verify, paths
from b4519b_reader import angles, branch, phase, score, vote
from b4519b_score import table

I, R, _, ARM, L, H, W = CASE
NAMES = ['Rnet_R', 'V_R', 'Rnet_V', 'V_V', 'Rnet_true', 'V_true']
SCORES = ['both_high', 'J_only', 'Rnet_only', 'neither']


def group(raw, out, law, spec):
    y = true_link(raw, out, ROWS)
    c = out['choice'][:, -1]
    rev = np.full(len(I), law[0] != 'F')
    mistakes = np.empty((len(I), 6), bool)
    margin = np.empty(len(I))
    status = np.empty((len(I), 2), bool)
    for k in (0, 1):
        lane = c == k
        idx = out['lookup'][k]
        a, parity = angles(out['state'][I, R, 2], out['prefix'][I, R, 4],
                           out['tail'][idx[:, 3]], out['each'][idx[:, :3]], bool(k))
        decisions = [phase(a, bool(k), spec['thresholds']), phase(a, bool(k), [1., 1.])]
        same(np.column_stack(decisions), out['stages'][:, k])
        z = []
        for stage in [*decisions, rev]:
            x = branch(a, bool(k), stage, spec['location'])
            z.extend([score(x, spec['Rnet']), vote(a, bool(k), stage, True)])
        values = np.column_stack(z)
        mask = out['mask'][:, k, None]
        pick = np.where(mask == 3, (values >= 0) ^ parity[:, None], mask == 2)
        same(pick[:, 0], out['extra'][:, k, -1])
        same(pick[:, 3], out['extra'][:, k, 2])
        same(values[:, 0], out['values'][:, k, -1])
        mistakes[lane] = (pick != y[:, None])[lane]
        status[lane] = (np.column_stack(decisions) != rev[:, None])[lane]
        margin[lane] = values[lane, 0]
    j = out['policies'][ROWS, c, 4, 0] != y
    high = abs(out['margins'][ROWS, c, 2]) >= np.log(19.)
    level = abs(margin) >= np.log(19.)
    common = np.stack([high & level, high & ~level, ~high & level, ~high & ~level], 1)
    same(common.sum(1), np.ones(len(I)))
    return dict(errors=group_sum(mistakes, CASE), route=group_sum(status, CASE),
                total=group_sum(common, CASE), J=group_sum(common & j[:, None], CASE),
                Rnet=group_sum(common & mistakes[:, :1], CASE),
                fixed=group_sum(mistakes[:, :4] & ~mistakes[:, [4, 5, 4, 5]], CASE),
                lost=group_sum(~mistakes[:, :4] & mistakes[:, [4, 5, 4, 5]], CASE))


def mechanism(lock):
    roster = verify(lock)
    spec = parameters()
    data = []
    for j in range(SHARDS):
        parts = [group(*(load(p) for p in paths(law, j)), law, spec) for law in LAWS]
        data.append({k:np.stack([v[k] for v in parts], 1) for k in parts[0]})
    g = {k:np.concatenate([v[k] for v in data]) for k in data[0]}
    original = load(HERE/'groups.npz')
    same(g['route'], original['routing'][..., 2, :])
    same(20*g['errors'][..., 0], original['loss'][..., 2, -1])
    same(20*g['errors'][..., 3], original['loss'][..., 2, 10])
    same(g['Rnet'].sum(-1), g['errors'][..., 0])
    same(20*g['J'].sum(-1), original['loss'][..., 2, 4])
    same(g['J'][..., :2].sum(-1), original['high_wrong'][..., 2, 0])
    same(g['Rnet'][..., [0, 2]].sum(-1), original['high_wrong'][..., 2, 2])
    same(g['errors'][..., :4]-g['errors'][..., [4, 5, 4, 5]], g['fixed']-g['lost'])
    path = HERE/'routing.npz'
    if not path.exists():
        save(path, **g)
    copy = load(path)
    for k in g:
        same(copy[k], g[k])
    errors, overlap = [], []
    for a, law, panel in product(range(2), ('All', 'F', 'L', 'R'), ('All', 'S', 'A')):
        keep = roster['keep']
        modes = [k for k, name in enumerate(LAWS) if name.startswith(law) or law == 'All']
        cells = [0, 1] if panel == 'All' else ['SA'.index(panel)]
        v = {k:x[keep][:, modes, a][:, :, cells].sum((0, 1, 2), dtype='i8') for k, x in g.items()}
        header = dict(arm='XY'[a], motion=law, panel=panel)
        rr, vr, rv, vv, rt, vt = v['errors']
        # Mean of the two exact orders for changing the route and identity function.
        routing = int((rr-rv)+(vr-vv))/2
        scoring = int((rr-vr)+(rv-vv))/2
        assert rr-vv == routing+scoring
        errors.append(dict(**header, n=v['total'].sum(), R_wrong_stage=v['route'][0],
                           V_wrong_stage=v['route'][1], **dict(zip(NAMES, v['errors'], strict=True)),
                           Rnet_minus_V=rr-vv, routing_part=routing, scoring_part=scoring,
                           Rnet_fixed_true=v['fixed'][0], Rnet_lost_true=v['lost'][0],
                           V_fixed_true=v['fixed'][3], V_lost_true=v['lost'][3]))
        for t, level in enumerate(SCORES):
            overlap.append(dict(**header, status=level, n=v['total'][t], J_wrong=v['J'][t],
                                Rnet_wrong=v['Rnet'][t]))
    table('routing', errors)
    table('overlap', overlap)
    dump(HERE/'routing.json', dict(lock=lock, order=NAMES, scores=SCORES, verified=True))
    print('ROLE_MECHANISM', len(errors), len(overlap))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    mechanism(ap.parse_args().lock)
