"""B45.19b post-score diagnosis. No policy changes or new inferential tests.

Decompose disagreements of two sealed answers by visible sign patterns.
Recover exact pixel lower bounds within motion, group, rig and execution.
"""
import argparse
from itertools import product
import numpy as np
from b4518_core import load, save, dump, same
from b4518d_score import symbols
from b4519_ceiling import label
from b4519b_design import CASE, ROWS, HERE, LAWS, SHARDS, verify, paths
from b4519b_score import table

I, R, M, A, L, H, W = CASE
CELL = ['different_stage', 'one_same', 'one_split', 'two_agree', 'two_conflict',
        'two_parallel', 'two_crossed']
MEASURE = ['n', 'Rnet_wrong', 'V_wrong', 'Rnet_only_wrong', 'V_only_wrong', 'both_wrong',
           'high', 'high_wrong', 'Rnet_wrong_stage', 'V_wrong_stage']
BOUND = ['n', 'classes', 'mixed_rows', 'tied_rows', 'floor', 'Rnet_wrong', 'V_wrong']


def axis(x):
    z = x[..., 1, :]-x[..., 0, :]
    return z[..., 0]+1j*z[..., 1]


def exact(raw, out, y, c, e1, e2):
    # Within (group, rig, execution, arm, law), the paid prefix and metadata
    # are fixed. Do not tell the classifier which exposures were faulty.
    image = symbols(raw)
    source = out['key'][out['lookup'][c, ROWS]]
    frames = image[source, [0, 1]].reshape(len(I), -1)
    keys = np.column_stack([I, R, M, A, c, frames])
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    query = out['address'][ROWS, c]
    status = (M == 1) & (raw['flip'][I] == query+1)
    for answer in [query, status, out['policies'][ROWS, c], out['extra'][ROWS, c]]:
        same(answer[first][inverse], answer)
    freq = np.bincount(inverse*2+y, minlength=len(first)*2).reshape(-1, 2)
    mixed = freq.min(1) > 0
    tied = freq[:, 0] == freq[:, 1]
    count = np.zeros((40, 2, len(BOUND)), 'i4')
    classes = np.column_stack([freq.sum(1), np.ones(len(first), int),
                               mixed*freq.sum(1), tied*freq.sum(1), freq.min(1)])
    np.add.at(count[..., :5], (I[first], A[first]), classes.astype('i4'))
    np.add.at(count[..., 5:], (I, A), np.column_stack([e1, e2]).astype('i4'))
    assert (count[..., 4:5] <= count[..., 5:]).all()
    return count


def inspect(raw, out, law):
    c = out['choice'][:, -1]
    start = out['prefix'][I, R, 4]
    lookup = out['lookup'][c, ROWS]
    end = out['tail'][lookup[:, 3]]
    y = label(start, raw['actual'][I, W, 4]) ^ label(end, raw['actual'][I, W, 10])
    eyes = axis(out['each'][lookup[:, :3]])
    speed = np.sign(out['state'][I, R, 2])[:, None]
    f, g = axis(start)[:, None], axis(end)[:, None]
    def turn(u, v):
        return .5*speed*np.angle((u/v)**2)
    a, e = turn(eyes[:, 0], f), turn(g, eyes[:, 2])
    b = np.where(c[:, None] == 1, turn(g, eyes[:, 1]), turn(eyes[:, 1], f))
    rev, fixed = out['stages'][ROWS, c].T
    # Visible bins: stage mismatch takes precedence over all other descriptors.
    first = np.sign(np.where(rev[:, None], e, a))
    second = np.sign(b)
    active = rev == c
    equal = first[:, 0] == first[:, 1]
    yes = first == second
    consistent = yes.any(1)
    contradiction = yes.all(1) & ~equal
    cell = np.select([rev != fixed, ~active & equal, ~active, contradiction, consistent, equal],
                     [0, 1, 2, 4, 3, 5], default=6)
    # A separate offline sign check, never accessible to the reader.
    late = law[0] != 'F'
    actual = raw['parameters'][I, 3]*(1-2*W)
    reference = np.where((g/f).real[:, 0] < 0, 1-y, y)
    same(actual > 0, reference)
    pos = np.column_stack([L, H])
    lo = .358*np.pi/1.864
    hi = .699*np.pi/1.864
    sign_a = actual[:, None]*np.where(pos == (3 if late else 0), -1, 1)
    sign_b = actual[:, None]*np.where(pos == (2 if late else 1), -1, 1)
    no = e if late else a
    ok = c == late
    err_a = no-lo*sign_a
    err_b = b[ok]-hi*sign_b[ok]
    def record(x, sign, delta):
        return dict(n=x.size, changed=int((np.sign(x) != sign).sum()),
                    max_abs=float(np.abs(delta).max()) if x.size else 0.)
    a_stats = record(no, sign_a, err_a)
    b_stats = record(b[ok], sign_b[ok], err_b)
    e1 = out['extra'][ROWS, c, 7] != y
    e2 = out['extra'][ROWS, c, 2] != y
    high = abs(out['values'][ROWS, c, 5]) >= np.log(19.)
    values = np.column_stack([np.ones(len(I)), e1, e2, e1 & ~e2, e2 & ~e1,
                              e1 & e2, high, high & e1, rev != late, fixed != late])
    result = np.zeros((40, 2, 2, len(CELL), len(MEASURE)), 'i4')
    np.add.at(result, (I, A, (L != H).astype(int), cell), values.astype('i4'))
    return result, exact(raw, out, y, c, e1, e2), (a_stats, b_stats)


def diagnose(lock):
    roster = verify(lock)
    main = load(HERE/'groups.npz')
    pieces, floors, checks = [], [], []
    for j in range(SHARDS):
        records = [inspect(*(load(p) for p in paths(law, j)), law) for law in LAWS]
        pieces.append(np.stack([r[0] for r in records], 1))
        floors.append(np.stack([r[1] for r in records], 1))
        checks.extend([r[2] for r in records])
    terms, counts = np.concatenate(pieces), np.concatenate(floors)
    total = terms.sum(4)
    same(total[..., 0], main['n'][..., 2])
    same(20*total[..., 1], main['loss'][..., 2, 15])
    same(20*total[..., 2], main['loss'][..., 2, 10])
    same(total[..., 6], main['high'][..., 2, 2])
    same(total[..., 7], main['high_wrong'][..., 2, 2])
    same(total[..., 8:], main['routing'][..., 2, :])
    same(total.sum(3)[..., 1:3], counts[..., 5:])
    file = HERE/'conflicts.npz'
    if not file.exists():
        save(file, terms=terms, counts=counts)
    frozen = load(file)
    same(terms, frozen['terms'])
    same(counts, frozen['counts'])
    released = roster['keep']
    rows, limits = [], []
    for arm, motion in product((0, 1), ('All', 'F', 'L', 'R')):
        ids = [k for k, lab in enumerate(LAWS) if lab[0] == motion or motion == 'All']
        history = counts[released][:, ids, arm].reshape(-1, len(BOUND)).sum(0)
        limits.append(dict(arm='XY'[arm], motion=motion, **dict(zip(BOUND, history, strict=True))))
        for panel in ('All', 'S', 'A'):
            x = terms[released][:, ids, arm]
            if panel != 'All':
                x = x[:, :, 'SA'.index(panel)]
            outcome = x.reshape(-1, len(CELL), len(MEASURE)).sum(0)
            for name, v in zip(CELL, outcome, strict=True):
                rows.append(dict(arm='XY'[arm], motion=motion, panel=panel, cell=name,
                                 **dict(zip(MEASURE, v, strict=True))))
    table('conflicts', rows)
    table('bounds', limits)
    def tally(t):
        return dict(n=sum(r[t]['n'] for r in checks), changed=sum(r[t]['changed'] for r in checks),
                    max_abs=max(r[t]['max_abs'] for r in checks))
    dump(HERE/'conflicts.json', dict(lock=lock, measure=MEASURE, cell=CELL, bound=BOUND,
                                     near=tally(0), far=tally(1)))
    print('ROLE_CONFLICTS', len(rows), len(limits), tally(0), tally(1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    diagnose(ap.parse_args().lock)
