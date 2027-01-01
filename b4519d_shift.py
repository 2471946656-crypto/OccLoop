"""Post-score mechanism audit for the timing failure.

No parameter fitting or substitute policy. Evaluate the frozen A6 formula on
ideal D observations and look up the matching clean sixth pair already sealed
in the experiment. No prefix selected here is ever sent to the reader.
"""
import argparse
from collections import Counter, defaultdict
import numpy as np
from b4518_core import same, load
from b4519_witness import true_link
from b4519d_design import HERE, paths, verify, LAWS, SHARDS, ROWS, CASE
from b4519d_score import table

I, R, M, A, L, H, W = CASE


def risk(u, x):
    """An exact symmetric pair of turns (x,x)."""
    def blur(t):
        return (np.arctan(50*(t+.105))-np.arctan(50*(t+.008))
                +np.arctan(50*(t-.008))-np.arctan(50*(t-.105)))/(.194*np.pi)
    mu = .358*np.pi/1.864
    hazard = ((blur(x+mu)+blur(x-mu))/2.)**2
    common = sum((50/(np.pi*(1+(50*(x-.358*p))**2)))**2
                 for p in [.8+.12*(u-.95), 1.6+.15*(u-.95)])
    return hazard, common


def row_on_grid(u):
    vals = []
    for name, p in [('L', .8+.12*(u-.95)), ('R', 1.6+.15*(u-.95)), ('D', .05+1.4*u)]:
        hazard, common = risk(u, .358*p)
        assert name == 'D' or hazard < common
        vals.append(dict(law=name, speed=u, turn=.358*p, hazard=hazard, common=common,
                         early=int(hazard >= common)))
    return vals


def run(lock):
    verify(lock)
    g = load(HERE/'groups.npz')
    grid = [r for q in range(80, 111) for r in row_on_grid(q/100)]
    groups, joint = {}, defaultdict(Counter)
    # The alternate row places both potential replacements in b, so a is clean.
    # No other metadata, first-five exposures or real identities change.
    ref = ROWS+8*(1-L)+2*(1-H)
    same(CASE[[0, 1, 2, 3, 6]][:, ref], CASE[[0, 1, 2, 3, 6]])
    same(CASE[4:6, ref], 1)
    hit = (L == 0).astype(int)+(H == 0)
    for j in range(SHARDS):
        for law in LAWS:
            if law[0] != 'D':
                continue
            src, *files = paths(law, j)
            raw = load(src)
            allow = raw['keep'][I]
            u = raw['parameters'][:, 4]
            hazard, common = risk(u, .358*(.05+1.4*u))
            ideal = hazard >= common
            for file in files:
                out = load(file)
                truth = true_link(raw, out, ROWS)
                current = out['timings'][:, 5]
                actual = current == 0
                clean = actual[ref]
                assert (out['timings'][:, 2] == 1).all()
                same(actual, out['likelihood'][:, 1] >= out['likelihood'][:, 2])
                same(actual[hit == 0], clean[hit == 0])
                same(out['lookup'][0, hit == 0, 0], out['lookup'][0, ref[hit == 0], 0])
                # Check the reference from raw source links. At a, both eyes
                # must use the clean image from the same world and shutter order.
                order = ((M != 0) & (raw['flip'][I] == 1)).astype(int)
                clean_id = raw['link'][I, R, order, W, 0]
                same(out['key'][out['lookup'][0, ref, 0]], np.column_stack([clean_id, clean_id]))
                status = ((M[:, None] == 1) & (raw['flip'][I, None] == out['address']+1))
                wrong = out['joint'][:, :, -1] != truth[:, None, None]
                loss = (wrong.sum(2)+18*np.where(status, wrong[:, :, 1], wrong[:, :, 0]))
                i_cost, a_cost = loss[:, 1], loss[ROWS, current]
                double = (L == 3) & (H == 3)
                columns = dict(n=allow, switch=actual, no_fault=hit == 0,
                               switch_no_fault=actual & (hit == 0), clean_early=clean,
                               switch_clean_late=actual & ~clean, stay_clean_early=~actual & clean,
                               switch_double=double & actual,
                               switch_I20=i_cost*actual, switch_A620=a_cost*actual)
                for idx in np.flatnonzero(raw['keep']):
                    seed = int(raw['seed'][idx])
                    values = groups.setdefault(seed, dict(speed=float(u[idx]), ideal_hazard=float(hazard[idx]),
                                                          ideal_common=float(common[idx]),
                                                          ideal_early=int(ideal[idx])))
                    for key, count in columns.items():
                        values[key] = values.get(key, 0)+int(count[I == idx].sum())
                labels = np.column_stack([ideal[I], clean, hit, double])
                for code in np.unique(labels[allow], axis=0):
                    sel = np.all(labels == code, axis=1) & allow
                    changed = sel & actual
                    s = joint[tuple(map(int, code))]
                    s.update(n=sel.sum(), switch=changed.sum(), switched_I20=i_cost[changed].sum(),
                             switched_A620=a_cost[changed].sum(), stable20=a_cost[sel & ~actual].sum())
    assert set(groups) == set(g['seed'][g['keep']])
    assert all(v['n'] == 2048 and v['no_fault'] == 1152 for v in groups.values())
    assert sum(v['n'] for v in joint.values()) == 147456
    for key, clock in [('switched_I20', 2), ('switched_A620', 5)]:
        check = sum(v[key]+v['stable20'] for v in joint.values())
        assert check == g['loss'][g['keep']][:, 1::2, :, :, clock, -1].sum()
    table('ideal', grid)
    table('shift', [dict(seed=x, **v) for x, v in sorted(groups.items())])
    table('changes', [dict(ideal_early=a, clean_early=b, at_a=c, both_e=d, **v)
                      for (a, b, c, d), v in sorted(joint.items())])
    print('JOINT_SHIFT', len(grid), len(groups), len(joint))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    run(ap.parse_args().lock)
