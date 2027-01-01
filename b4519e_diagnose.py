"""Describe frozen decision equivalence, tail failures and the cost of binning.

No refitting, optimization, new policy, or confirmatory comparison.
"""
import argparse
import numpy as np
from b4518_core import dump, load, same
from b4519_witness import true_link
from b4519e_design import verify, HERE, CASE, ROWS, LAWS, paths, model, CLOCKS
from b4519e_policy import risks, allow
from b4519e_meter import CUTS, DIMS
from b4519e_score import table

I, R, M, A, L, H, W = CASE


def certificate(rule):
    # Prove a sufficient containment on every allowed cell, including unseen ones.
    control = rule['selected']['Shield']
    choices = allow(rule, control['penalty'])
    permitted = choices[:, :2].all(1)
    rows = []
    for i in np.flatnonzero(permitted):
        coords = [int(x) for x in np.unravel_index(i, DIMS)]
        g_lower = (0, *CUTS[0])[coords[0]]
        w_upper = (*CUTS[2], None)[coords[2]]
        included = (g_lower >= control['tau'] and w_upper is not None and w_upper <= 120)
        rows.append(dict(cell=int(i), min_g_inclusive=g_lower, max_w_exclusive=w_upper,
                         inside=int(included)))
    assert all(x['inside'] for x in rows)
    table('containment', rows)
    return dict(allowed=[x['cell'] for x in rows], bins=len(permitted),
                pooled_only=np.flatnonzero(choices[:, 2] & ~permitted).tolist(),
                gate_implied=True)


def run(lock):
    verify(lock)
    rule = model()
    classification = certificate(rule)
    p = risks(rule)
    g = load(HERE/'groups.npz')
    released = g['keep']
    transfer = (g['score'][:, :, -1, -1]-g['score'][:, :, 3, -1]).astype(int)
    delta = transfer@np.array([3, 3, 1, 1, 1, 1, 1, 1])
    worst = np.flatnonzero(released & (delta == delta[released].max()))
    cases = []
    checks = np.zeros(4, int)
    breakdown = np.zeros((192, 4, 3, 3), int)
    for j in range(4):
        for m, law in enumerate(LAWS):
            src, *files = paths(law, j)
            raw = load(src)
            valid = raw['keep'][I]
            for b, file in enumerate(files):
                out = load(file)
                clocks = np.column_stack([out['timings'], out['added_times']])
                z = clocks[:, CLOCKS.index('Z')]
                shield = clocks[:, CLOCKS.index('Shield')]
                checks += [len(I), valid.sum(), (clocks[:, 2] != z).sum(),
                           (clocks[:, CLOCKS.index('Open')] != shield).sum()]
                y = true_link(raw, out, ROWS)
                bit = ((M[:, None] == 1) & (raw['flip'][I, None] == out['address']+1)).astype(int)
                def error(value):
                    return out['joint'][ROWS[:, None], [0, 1], -1, value] != y[:, None]
                e, f = error(bit), error(1-bit)
                def change(x):
                    return x[:, 1].astype(int)-x[:, 0]
                benefit = 19*(change(e) > 0)+(change(f) > 0)
                damage = 19*(change(e) < 0)+(change(f) < 0)
                used = (L == 0).astype(int)+(H == 0)
                cell = out['cell']
                advance = valid & (z == 1) & (shield == 0)
                np.add.at(breakdown[:, m//2], (cell[advance], used[advance]),
                          np.column_stack([I >= 0, benefit, damage])[advance])
                rare = advance & (damage > 0) & np.isin(j*40+I, worst)
                for n in ROWS[rare]:
                    cases.append(dict(seed=raw['seed'][I[n]], law=law, block=b, row=n,
                                      rig=R[n], mode=M[n], source=('OO', 'PP', 'OP', 'PO')[2*b+A[n]],
                                      left='abde'[L[n]], right='abde'[H[n]], world=W[n], label=int(y[n]),
                                      cell=cell[n], g=out['residual'][n, 0], f=out['residual'][n, 1],
                                      w=out['residual'][n, 2], o=out['residual'][n, 3],
                                      harm20=damage[n], rescue20=benefit[n], pair=clocks[n, 9]))
    assert checks[3] == 0 and checks[0] == 655360 and checks[1] == 589824
    same(breakdown.sum(0), g['spent'][released, :, -1].sum(0).reshape(4, 2, 3, 3).sum(1))
    same(breakdown.sum((1, 2)), g['bins'][released, :, :, 1].sum((0, 1)))
    details = []
    for cell, motion, spent in np.argwhere(breakdown[..., 0]):
        n, saved, harmed = breakdown[cell, motion, spent]
        details.append(dict(cell=cell, motion='FDNK'[motion], used=spent, n=n, rescue20=saved,
                            harm20=harmed, pooled_rescue=p[cell, 2, 0], pooled_harm=p[cell, 2, 1]))
    table('advance', details)
    if cases:
        table('tail', cases)
    dump(HERE/'diagnose.json', dict(lock=lock, classification=classification,
                                    records=checks.tolist(), worst_seeds=g['seed'][worst].tolist(),
                                    worst_increase60=int(delta[worst[0]]), tail_events=len(cases)))
    print('RISK_CELLS', len(details), checks, len(cases))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    run(ap.parse_args().lock)
