"""Descriptive sensitivity to motion prevalence. No model choice or new validation tests."""
import argparse
import numpy as np
from b4518_core import load, same
from b4519e_design import verify, HERE, CLOCKS, HEADS
from b4519e_score import table


def run(lock):
    verify(lock)
    g = load(HERE/'groups.npz')
    keep = g['keep']
    # Every group contributes 1024 unique records to each of four motions.
    costs = g['score'][keep].reshape(144, 4, 2, 13, 27).sum(2, dtype='i8')
    saved, harm = [g[k][keep].reshape(144, 4, 2, 13, 27).sum(2, dtype='i8')
                   for k in ['recover', 'damage']]
    same(saved-harm, costs[:, :, 3:4]-costs)
    summary, shift = [], []
    for name in ['Joint', 'Fixed']:
        h = HEADS.index(name)
        for k, clock in enumerate(CLOCKS):
            if clock == 'Z':
                continue
            for j, law in enumerate('FDNK'):
                b = int(saved[:, j, k, h].sum())
                a = int(harm[:, j, k, h].sum())
                val = saved[:, j, k, h]-harm[:, j, k, h]
                summary.append(dict(reader=name, clock=clock, motion=law, n=147456,
                                    rescue20=b, harm20=a, net20=b-a, double_harm_net20=b-2*a,
                                    improved_groups=(val > 0).sum(), harmed_groups=(val < 0).sum(),
                                    worst20=val.min(), best20=val.max(),
                                    worst_group=int(g['seed'][keep][val.argmin()])))
        for k in ['Shield', 'Pair', 'Gap', 'A6']:
            for ref in ['Z', 'Pair', 'A6']:
                if k == ref:
                    continue
                net = costs[:, :, CLOCKS.index(ref), h]-costs[:, :, CLOCKS.index(k), h]
                for j, law in enumerate('DNK', 1):
                    f, q = int(net[:, 0].sum()), int(net[:, j].sum())
                    # Gain in expected errors per 147456 records at frequency p:
                    # p*f/20 + (1-p)*q/20. A tie at an endpoint is not a win.
                    if f == q:
                        condition = 'all' if f > 0 else 'none'
                        boundary = ''
                    elif max(f, q) <= 0:
                        condition, boundary = 'none', ''
                    elif min(f, q) > 0:
                        condition, boundary = 'all', ''
                    else:
                        condition = 'above' if f > q else 'below'
                        boundary = -q/(f-q)
                    shift.append(dict(reader=name, clock=k, reference=ref, second=law,
                                      gain20_F=f, gain20_second=q, better=condition,
                                      critical_fraction_F=boundary,
                                      gain_pp_F10=(f+9*q)/200/147456*100,
                                      gain_pp_F25=(f+3*q)/80/147456*100,
                                      gain_pp_F50=(f+q)/40/147456*100))
    table('transfers', summary)
    table('prevalence', shift)
    print('RISK_MIXTURE', len(summary), len(shift))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    run(ap.parse_args().lock)
