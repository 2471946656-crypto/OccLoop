"""Describe where a residual-based override can still improve V, with exact paired checks."""
import argparse
from collections import defaultdict
from itertools import product
import numpy as np

from b4518_core import load, same
from b4519_witness import true_link
from b4519c_design import HERE, CASE, ROWS, SHARDS, CLOCKS, LAWS, verify, paths
from b4519c_score import table

I, R, _, _, L, H, W = CASE
TWIN = ROWS ^ 33
BINS = ['other_stage', 'double', 'concordant', 'different']
FIELDS = ['n', 'V_wrong', 'bound', 'Mix_saved', 'Mix_lost', 'D_saved', 'D_lost',
          'clean_eyes', 'clean_direction_missed', 'V_disobeyed_concordance']


def vector(x):
    z = x[..., 1, :]-x[..., 0, :]
    return z[..., 0]+1j*z[..., 1]


def audit(raw, out, law, result):
    y = true_link(raw, out, ROWS)
    same(1-y, y[TWIN])
    phase = int(law[0] != 'F')
    hit = np.column_stack([L, H]) == 3*phase
    begin = vector(out['prefix'][I, R, 4])
    end = vector(out['tail'][out['lookup'][0, :, -1]])
    parity = (end/begin).real < 0
    near = vector(out['each'][out['lookup'][0, :, 2*phase]])
    same(near, vector(out['each'][out['lookup'][1, :, 2*phase]]))
    relative = end[:, None]/near if phase else near/begin[:, None]
    angle = np.angle(relative**2)*np.sign(out['state'][I, R, 2:3])/2
    aligned = (angle[:, 0]*angle[:, 1]) > 0.
    sign_id = (angle >= 0) ^ parity[:, None]
    for k in [2, 4, 5]:
        c = out['timings'][:, k]
        v = out['extra'][ROWS, c, 2]
        wrong = v != y
        flip_d = out['added'][ROWS, c, 0] != v
        flip_m = out['added'][ROWS, c, 1] != v
        valid = out['stages'][ROWS, c, 1] != c
        assert not ((flip_m | flip_d) & ~valid).any()
        for label, gate in [('V_single', valid), ('agreed_single', out['layer'][ROWS, c] == 1)]:
            subset = gate & raw['keep'][I]
            actual = c != phase
            # The twin exists in the same block, at the same clock, with the same gate.
            paired = subset & actual & hit.all(1)
            same(paired, paired[TWIN])
            for x in [v, flip_d, flip_m]:
                same(x[paired], x[TWIN[paired]])
            assert 2*wrong[paired].sum() == paired.sum()
            cat = np.select([~actual, hit.all(1), aligned], [0, 1, 2], 3)
            for t, name in enumerate(BINS):
                mask = subset & (cat == t)
                clean = mask[:, None] & ~hit
                incorrect = clean & (sign_id != y[:, None])
                saved, harmed = mask & wrong, mask & ~wrong
                counts = [mask.sum(), saved.sum(), int((paired & mask).sum())//2,
                          (saved & flip_m).sum(), (harmed & flip_m).sum(),
                          (saved & flip_d).sum(), (harmed & flip_d).sum(),
                          clean.sum(), incorrect.sum(),
                          (mask & aligned & actual & (v != sign_id[:, 0])).sum()]
                result[CLOCKS[k], label, name] += np.array(counts, 'i8')


def main(lock):
    verify(lock)
    data = defaultdict(lambda:np.zeros(len(FIELDS), 'i8'))
    for law, j in product(LAWS, range(SHARDS)):
        raw_path, *answers = paths(law, j)
        raw = load(raw_path)
        for path in answers:
            audit(raw, load(path), law, data)
    g = load(HERE/'groups.npz')
    reduced = g['loss'][g['keep']].sum((0, 1, 2, 3))
    rows = []
    for k, label in product([2, 4, 5], ['V_single', 'agreed_single']):
        tag = CLOCKS[k]
        values = [data[tag, label, cat] for cat in BINS]
        total = sum(values)
        if label == 'V_single':
            same(total[5]-total[6], (reduced[k, 10]-reduced[k, 16])//20)
        else:
            same(total[0], g['layer_n'][g['keep']][:, :, :, :, k, 1].sum())
        same(total[3]-total[4], (reduced[k, 10]-reduced[k, 17])//20)
        assert total[1] >= total[2] and values[1][3] == values[1][4] and values[1][5] == values[1][6]
        for cat, v in zip(BINS+['All'], values+[total], strict=True):
            rows.append(dict(clock=tag, gate=label, category=cat, **dict(zip(FIELDS, v, strict=True))))
        print('TRUST_LIMIT', tag, label, total.tolist())
    table('certificate', rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
