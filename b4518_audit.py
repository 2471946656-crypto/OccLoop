"""Rebuild clocks, paths, five readers and labels without B45.18 production or score modules.

Use complex axes, an independent brightness estimator and exhaustive path screening.
Group-level losses and the complete pre-reply action tables are checked separately.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import combinations
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np
import b4513_reference as geom
import b4513_guard_audit as curves
import b4514_verify as audit
from b4515c_verify import reconstruct_policy
import b4515g_review as turns
import b4515m_sensorcheck as sensor
import b4517_audit as engine
import b4517_calcheck as calibration
from b4517a_verify import load_models
from b4518_margin import Margin
from b4518_core import STATIC, CLOCKS
from b4518_core import ROOT, LAWS, SIZE, check, require, dump, load, path, parts, scene, same

TIME = np.array([-1., -.75, -.50, -.25, 0., .375, .75, 1., 1.25, 1.625, 2.])
TICKETS = np.array([[0, 1, 2, 3, 4, *abc, 10] for abc in combinations(range(5, 10), 3)])
SHAPE = (SIZE, 2, 2, 9, 2)


def gap(a, b, stats, name, tol=1.e-8):
    error = float(abs(a-b).max())
    stats['max_'+name] = max(stats['max_'+name], error)
    assert error <= tol, (name, error)


def analyze(frames, hom):
    """Independent moment calculation in groups of nine with explicit padding."""
    n, m = frames.shape[:2]
    slots = np.arange(((m+8)//9)*9).clip(max=m-1)
    pieces = []
    for j in range(0, n, 8):
        data = frames[j:j+8, slots]
        matrix = np.repeat(hom[j:j+8], len(slots)//9, axis=0)
        body = data.reshape(-1, 19200)
        a, b = np.nonzero(body)
        count = np.bincount(a, minlength=len(body)).reshape(-1, 9, 2)
        fields = audit.camera(count, b, body[a, b], matrix)
        pieces.append([v.reshape(len(data), -1, *v.shape[2:])[:, :m] for v in fields])
    return tuple(np.concatenate(v) for v in zip(*pieces, strict=True))


def measurements(raw, out, calibration_values, stats):
    h = raw['hom']
    frames = [sensor.balance(raw['white'][:, k], h)[0] for k in range(4)]
    before = engine.historical([engine.summary(f, h, np.zeros(len(h)), stats) for f in frames])
    lag = raw['width'][:, 4]*raw['polarity'][:, 4]*.375
    first, states = [], []
    for rig in range(2):
        entry = sensor.balance(raw['entry'][:, rig], h)[0]
        term = engine.summary(entry, h, lag, stats)
        rate = engine.speed(entry, h, term['angle'], lag)
        data = engine.compare(before, term, rate)['memory']
        act = calibration.activate(data, calibration_values)
        states.append(np.column_stack([act[:, 6], act[:, 5], before[0]]))
        first.append(analyze(np.stack([*frames, entry], axis=1), h))
    state = np.stack(states, axis=1)
    gap(state, out['state'], stats, 'state', 1.e-6)
    past = tuple(np.stack(cols, axis=1) for cols in zip(*first, strict=True))
    gap(past[0], out['prefix'], stats, 'prefix', 1.e-11)
    counts = raw['counts'].ravel()
    lengths = np.r_[0, counts.cumsum(dtype='i8')]
    pos, parts = 0, []
    for i, n in enumerate(raw['length']):
        images = np.zeros((2*n, 19200), 'u1')
        sl = slice(lengths[2*pos], lengths[2*(pos+n)])
        r = np.repeat(np.arange(2*n), counts[2*pos:2*(pos+n)])
        images[r, raw['index'][sl]] = raw['pixels'][sl]
        fields = analyze(images.reshape(1, n, 2, 19200), h[i:i+1])
        parts.append([v[0] for v in fields])
        pos += n
    tails = tuple(np.concatenate(v) for v in zip(*parts, strict=True))
    gap(tails[0], out['tail'], stats, 'tail', 1.e-11)
    return state, past, tails


def axis(x):
    v = x[..., 1, :]-x[..., 0, :]
    return v[..., 0]+1j*v[..., 1]


def recover_clock(state, zero, first, params):
    a, b, speed = state.T
    ratio = axis(first)/axis(zero)*np.exp(-.375j*speed)
    dev = abs(np.angle(ratio**2))/2
    log = np.log(1+100*dev)
    values = np.column_stack([state[:, :2], abs(speed), dev, log, dev.clip(max=.1),
                              dev < .025, dev < .05, a*log, b*log])
    r = params['Rule']
    rule = (a >= r['memory']) & (dev <= r['residual'])
    scores = []
    for tag in ['Prefix', 'Phase', 'C']:
        f = params[tag]
        w = np.array(f['weights'])/f['scale']
        scores.append(((values[:, :len(w)]-f['mean'])*w).sum(1)+f['bias'])
    rows = [np.where(a >= 0, 8, 1), np.where(a >= 0, 5, 2), np.where(b >= 0, 5, 2),
            np.where(rule, 5, 2), *[np.where(s >= 0, 5, 2) for s in scores]]
    return np.column_stack(rows), np.column_stack(scores)


def alternate(raw, slots, law, case):
    """Reconstruct physical events for one slate. Never consult the saved chosen frames."""
    i, r, m, e, w = case
    miss = np.array([5, 6, 8, 9, 5, 6, 8, 9, 6 if law[0] == 'F' else 8])[e]
    result = []
    for j, stamp in enumerate(slots[5:], start=1):
        flip = (m != 0) & (j == raw['flip'][i])
        src = w.copy()
        hit = stamp == miss
        src[hit & (e <= 3)] = 2
        src[hit & (e >= 4) & (e <= 7)] = 3
        src[e == 8] += 4
        result.append(raw['link'][i, r, flip.astype(int), src, stamp-5])
    return np.column_stack(result), miss[:, None] == slots


def neural(x, rate, state, t, params, mask):
    v = axis(x[:, 4:])
    direction = state[:, 2] < 0
    unit = (v/abs(v))**2
    unit[direction] = unit[direction].conj()
    def pair(z):
        return [z.imag, z.real]
    z = rate[:, 4:]*np.where(direction, -1, 1)[:, None, None]
    vs = np.sort(z[:, :, :8], axis=2)
    obs = np.column_stack([state[:, :2], abs(state[:, 2]), np.tile(t[5:8], (len(v), 1)),
                           *pair(unit[:, 1:]/unit[:, :1]), *pair(unit[:, 1:4]/unit[:, 4:]),
                           *pair(unit[:, 1:]/unit[:, :-1]), z[:, :, 8],
                           .5*(vs[:, :, 3]+vs[:, :, 4])])
    data = (obs-params['mean'])/params['scale']
    lin = np.column_stack([data, np.ones(len(v))])@params['ridge']
    a, b, c, d = map(np.asarray, params['mlp'])
    hidden = np.tanh(np.einsum('ni,ih->nh', data, a)+b)
    values = np.column_stack([lin, (hidden*c).sum(1)+d[0]])
    swap = ((v[:, 4]*v[:, 0].conj()).real < 0)
    pred = np.logical_xor(values >= 0, swap[:, None])
    hard = np.where(mask[:, None] == 3, pred, (mask == 2)[:, None])
    return values, np.stack([hard, hard], -1)


def one_turn(x, valid, t):
    """One possible turn, checking all ordered pairs of intervals."""
    z = axis(x)
    for k in (3, 2, 1, 0):
        z[(z[:, k]*z[:, k+1].conj()).real < 0, k] *= -1
    with patch.object(turns.fixed, 'TIME', t):
        safe = turns.fixed.rebuild(x, valid)[2]
    allowed = np.zeros_like(valid, bool)
    for k in range(3):
        r, c = np.where(valid[:, 8*k:8*k+8] & safe[:, None])
        if len(r) == 0:
            continue
        include = np.arange(9) != k+5
        a = z[r][:, include]
        for s in range(3):
            a[(c & (1 << s)) != 0, 7-s] *= -1
        minimum, _ = turns.intervals(t[include], np.unwrap(np.angle(a), axis=1), np.arcsin(.04/abs(a)))
        allowed[r, 8*k+c] = minimum <= 1
    return allowed[:, ::2].any(1), allowed[:, 1::2].any(1)


def tradition(x, rate, t, models):
    model, ties, pair = models[:3]
    with ExitStack() as stack:
        for mod in (geom, curves, audit):
            stack.enter_context(patch.object(mod, 'T', t))
        codes, features, available = geom.rescreen(x)
        d = reconstruct_policy(x, codes, features, rate, model, ties)
    assert available.all()
    valid = codes % 4 == 0
    mask = valid[:, ::2].any(1).astype('i1')+2*valid[:, 1::2].any(1)
    d.update(center=x, cuts=codes, reading=rate)
    f = turns.prior.prev
    features, _, mixed, b, _ = f.rebuild(d)
    spec = pair['full']
    z = (features-spec['mean'])/spec['scale']
    fixed, follow = [2*f.head(z, spec[k])-1 for k in ['fixed', 'follow']]
    eligible = mixed & (mask == 3)
    blind = np.tile((b ^ (eligible & (fixed < 0)))[:, None], (1, 2))
    use_bit = eligible & (abs(fixed) < .9*abs(follow))
    learned = blind.copy()
    learned[use_bit, 0] = b[use_bit] ^ (follow[use_bit] < 0)
    learned[use_bit, 1] = 1-learned[use_bit, 0]
    guard = d['potential'][:, f.OLD.index('guard_dp')]
    base = np.stack([guard, blind, learned], axis=1)
    left, right = one_turn(x, valid, t)
    override = (mask == 3) & (left != right)
    base[override] = right[override, None, None]
    return d['address'], mask, codes, base



def dual_pass(x, rate, t, models, stats):
    """Retain strict and numerical-margin answers for a sensitivity check."""
    margin = Margin()
    with patch.object(geom, 'primal', margin):
        kept = tradition(x, rate, t, models)
    stats['decimal_rechecks'] += margin.rechecks
    if not margin.retained:
        return (*kept, *kept[2:])
    strict = tradition(x, rate, t, models)
    same(kept[0], strict[0])
    same(kept[1], strict[1])
    changed = kept[2] != strict[2]
    assert (strict[2][changed] == 1).all()
    affected = (kept[3] != strict[3]).any((1, 2))
    assert not (affected & ~changed.any(1)).any()
    for margins in margin.retained:
        gap, limit = map(float, margins[0])
        stats['max_gap_m'] = max(stats['max_gap_m'], gap)
        stats['max_gap_fraction'] = max(stats['max_gap_fraction'], gap/limit)
    return (*kept, *strict[2:])


def block(raw, pred, law, spec, models, stats, contacts=None):
    if contacts is None:
        contacts = []
    state, past, tails = measurements(raw, pred, models[-1], stats)
    case = np.array(list(np.ndindex(SHAPE))).T
    i, r, mode, event, w = case
    n = len(i)
    record = {k:v.reshape(n, *v.shape[5:]) for k, v in pred.items() if v.shape[:5] == SHAPE}
    probe = alternate(raw, TICKETS[2], law, case)[0][:, 0]
    choose, margin = recover_clock(state[i, r], past[0][i, r, 4], tails[0][probe], spec['timing'])
    same(choose, record['clock'])
    gap(margin, record['logit'], stats, 'timing', 1.e-5)
    assigned = np.column_stack([np.tile(np.arange(10), (n, 1)), choose,
                                np.full(n, 2 if law.startswith('F') else 5)])
    assert assigned.shape == (n, 18)
    same(TICKETS, np.array([[0, 1, 2, 3, 4, *v, 10] for v in combinations(range(5, 10), 3)]))
    yy, flags, equivalent = [], [], []
    for k, slots in enumerate(TICKETS):
        image, fault = alternate(raw, slots, law, case)
        if 5 in slots:
            same(image[:, 0], probe)
        equal = (image[::2] == image[1::2]).all(1)
        equivalent.append(equal)
        t = TIME[slots]
        def assemble(a, b):
            return np.concatenate([a[i, r], b[image]], axis=1)
        center, diff, info = (assemble(a, b) for a, b in zip(past, tails, strict=True))
        width, pol = raw['width'][i][:, slots], raw['polarity'][i][:, slots]
        rate = audit.gauges(diff, info, width, pol, models[0])
        address = abs(rate[:, 5:, 8]).argmax(1)
        same(address, record['address'][:, k])
        bit = (mode != 0) & (address == raw['flip'][i]-1)
        flags.append(bit)
        actual = raw['actual'][i, w][:, slots]
        truth, ref, intended, err = audit.labels(center, actual, fault)
        assert intended.any(1).all() and (err <= .02).all()
        assert (truth[::2] != truth[1::2]).all()
        yy.append(truth)
        stats['max_position'] = max(stats['max_position'], float(err.max()))
        stats['true_paths'] += int(ref.sum())
        codes = record['cuts'][:, k]
        assert not (ref & (codes % 4 != 0)).any()
        mask = record['mask'][:, k]
        assert ((mask & (1 << truth)) > 0).all()
        scores, extra = neural(center, rate, state[i, r], t, spec['reader'], mask)
        gap(scores, record['score'][:, k], stats, 'readout', 1.e-5)
        same(extra, record['policies'][:, k, 3:])
        # Reuse a calculation only for byte-identical complete packets.
        unique = {}
        take = []
        index = []
        for row, val in enumerate(zip(i, r, *image.T, strict=True)):
            if val not in unique:
                unique[val] = len(take)
                take.append(row)
            index.append(unique[val])
        take = np.asarray(take)
        stats['unique_packets'] += len(take)
        data = []
        for j in range(0, len(take), 384):
            q = take[j:j+384]
            data.append(dual_pass(center[q], rate[q], t, models, stats))
        query, bits, tests, older, strict, hard = (np.concatenate(v)[index] for v in zip(*data, strict=True))
        same(query, address)
        same(bits, mask)
        same(tests, codes)
        same(older, record['policies'][:, k, :3])
        boundary = tests != strict
        if boundary.any():
            assert not (ref & boundary).any()
            stats['strict_path_differences'] += int(boundary.sum())
            stats['strict_packet_differences'] += int(boundary.any(1).sum())
            stats['strict_conditional_differences'] += int((older != hard).sum())
            for a in np.flatnonzero(boundary.any(1)):
                cols = np.flatnonzero(boundary[a])
                decisions = np.flatnonzero(assigned[a] == k)
                row = dict(seed=int(raw['seed'][i[a]]), released=bool(raw['keep'][i[a]]),
                           law=law, rig='CJ'[r[a]], single=bool(mode[a]), event=int(event[a]),
                           world=int(w[a]), slate=STATIC[k], paths=cols.tolist(),
                           numerical=tests[a, cols].tolist(), strict=strict[a, cols].tolist(),
                           chosen_by=[(CLOCKS+['Informed'])[j] for j in decisions],
                           truth=int(truth[a]), mask=int(mask[a]), query=int(address[a]),
                           actual_bit=int(bit[a]), original_answers=older[a].tolist(),
                           strict_answers=hard[a].tolist())
                contacts.append(row)
        assert record['available'][:, k].all()
        assert (mask[:, None, None] & (1 << record['policies'][:, k])).all()
        stats['packets'] += n
        stats['path_slots'] += 24*n
        stats['conditional'] += 10*n
    y = np.column_stack(yy)
    first = np.arange(n)[:, None], assigned
    label = y[first]
    flag = np.column_stack(flags)[first]
    opt = record['policies'][first]
    err0, err1 = opt[..., 0] != label[:, :, None], opt[..., 1] != label[:, :, None]
    good, wrong = np.where(flag[..., None], err1, err0), np.where(flag[..., None], err0, err1)
    twins = (assigned[::2] == assigned[1::2]) & np.take_along_axis(
        np.column_stack(equivalent), assigned[::2], axis=1)
    same(opt[::2][twins], opt[1::2][twins])
    same(flag[::2][twins], flag[1::2][twins])
    same(label[::2][twins], 1-label[1::2][twins])
    stats['clock_assignments'] += int(choose.size)
    stats['forced_cases'] += int(label.size)
    stats['shards'] += 1

    def group(v):
        k = v.reshape(SIZE, 2, 2, 9, -1, 18, *v.shape[2:])
        return np.stack([k[:, :, :, a:b].sum((1, 2, 3, 4), dtype='i8')
                         for a, b in [(0, 4), (4, 8), (8, 9)]])
    return dict(loss=group(19*good+wrong), correct=group(good), flipped=group(wrong),
                query=group(flag), twins=group(twins), dual=group(record['mask'][first] == 3),
                early=group(assigned == 2), diverge=group(assigned[::2] != assigned[1::2]))


def review(split, lock, law, start, stop):
    grid = check()
    same(TIME, grid['times'])
    same(TICKETS, grid['slots'])
    if split == 'test':
        assert require('bound') == lock
    spec = json.loads((ROOT/'model.json').read_bytes())
    models = load_models()
    stats, totals, contacts = Counter(), {}, []
    full = law is None and start == 0 and stop is None
    for l, j in parts(split):
        if (law is not None and l != law) or j < start or (stop is not None and j >= stop):
            continue
        begin = perf_counter()
        a = block(scene(split, l, j), load(path(split, l, j, 'out')), l, spec, models, stats, contacts)
        for k, v in a.items():
            if k not in totals:
                totals[k] = np.zeros((3, len(grid[split+'_seed']), *v.shape[2:]), dtype='i8')
            totals[k][:, SIZE*j:SIZE*(j+1)] += v
        print('REVIEW', split, l, j, stats['packets'], round(perf_counter()-begin, 2), flush=True)
    if full and split == 'test':
        ref = load(ROOT/'groups.npz')
        for k, v in totals.items():
            same(v, ref[k])
        same(ref['seed'], grid['test_seed'])
        same(ref['keep'], grid['test_keep'])
        assert not ref['safety'].any()
        dump(ROOT/'replay.json', dict(manifest=lock, **stats, exact_at_original_margin=True,
                                      strict_equal=not contacts, contacts=contacts))
    if full and split == 'dev':
        dev = json.loads((ROOT/'develop.json').read_bytes())
        for j, tag in enumerate(('R', 'M')):
            same(totals['loss'][j].sum(0), dev['data'][tag]['error20'])
            same(totals['twins'][j].sum(0), dev['data'][tag]['twins'])
    print('REVIEWED', dict(stats), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', choices=['dev', 'test'])
    p.add_argument('--law', choices=LAWS)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--stop', type=int)
    p.add_argument('--lock')
    args = p.parse_args()
    review(args.split, args.lock, args.law, args.start, args.stop)
