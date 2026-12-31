"""Independent B45.18b remeasurement, policy replay and geometric audit.

No split-view generator, readout, scoring or fitting module is imported.
Validate each plane against the older, independent pixel simulator, then
construct the streams as dense images. Verify all scheduled decisions.
"""
import argparse
from collections import Counter
from itertools import product
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
from b4513_reference import rescreen
from b4514_verify import labels, gauges
from b4518_core import ROOT, REPO, digest, check, load, same, dump
from b4518_audit import (axis, geom, sensor, engine, calibration, analyze, gap, TIME,
                          load_models, dual_pass, Margin, recover_clock)
from b4518_optics import validate
from b4518p_check import motion
from b4518i_check import extrema

HERE = ROOT/'dual'
CHOICES = ['014', '034', 'U', 'Phase', 'C', 'V']
HEADS = ['G', 'B', 'H', 'K', 'J', 'T', 'T2', 'E']
DIM = (40, 2, 2, 2, 4, 4, 2)
SCHEDULES = [np.array([0, 1, 2, 3, 4, 5, j, 9, 10]) for j in [6, 8]]


def verify(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    for file, h in json.loads((HERE/'bound.json').read_bytes()).items():
        assert digest(REPO/file) == h
    design = load(HERE/'design.npz')
    for b in range(20):
        part = slice(b*20, b*20+20)
        order = np.random.default_rng([451801, 6, b]).permutation(20)
        same(1477800000+100*b+order, design['seed'][part])
        ranks = np.random.default_rng([451802, 6, b]).permutation(20)
        same(ranks < 18, design['keep'][part])
    for s, flip in zip(design['seed'], design['flip'], strict=True):
        assert flip == np.random.default_rng([451803, s]).integers(1, 5)
    return design


def prefix(raw, out, fitted, stats):
    h = raw['hom']
    frames = [sensor.balance(raw['white'][:, k], h)[0] for k in range(4)]
    hist = engine.historical([engine.summary(x, h, np.zeros(40), stats) for x in frames])
    lag = .375*raw['width'][:, 4]*raw['polarity'][:, 4]
    states, prefixes = [], []
    for r in [0, 1]:
        a = sensor.balance(raw['entry'][:, r], h)[0]
        opt = engine.summary(a, h, lag, stats)
        rate = engine.speed(a, h, opt['angle'], lag)
        z = calibration.activate(engine.compare(hist, opt, rate)['memory'], fitted)
        states.append(np.column_stack([z[:, 6], z[:, 5], hist[0]]))
        prefixes.append(analyze(np.stack(frames+[a], 1), h))
    old = np.stack(states, 1)
    fields = tuple(np.stack(col, 1) for col in zip(*prefixes, strict=True))
    gap(old, out['state'], stats, 'state', 1.e-6)
    gap(fields[0], out['prefix'], stats, 'prefix', 1.e-11)
    return old, fields


def measure(raw, out, stats):
    """Construct individual dense images. Intern raw bytes for collision checks."""
    db, eyes, key, order = [], [], [], []
    bright, at, n = raw['pixels'], raw['index'], raw['counts']
    offsets = np.r_[0, n.ravel().cumsum(dtype='i8')]
    lower = 0
    for i, count in enumerate(raw['length']):
        last = lower+count
        local = np.zeros((2*count, 19200), 'u1')
        j = slice(offsets[2*lower], offsets[2*last])
        local[np.repeat(np.arange(2*count), n[lower:last].ravel()), at[j]] = bright[j]
        local = local.reshape(count, 2, 19200)
        which = np.flatnonzero((out['key'][:, 0] >= lower) & (out['key'][:, 0] < last))
        index = out['key'][which]-lower
        assert index.min() >= 0 and index.max() < count
        pair = local[index, [0, 1]]
        h = raw['hom'][i:i+1]
        db.append([v[0] for v in analyze(pair[None], h)])
        each = []
        for cam in range(2):
            cells, restore = np.unique(index[:, cam], return_inverse=True)
            images = np.repeat(local[None, cells, cam:cam+1], 2, axis=2)
            each.append(analyze(images, h[:, [cam, cam]])[0][0, restore])
        eyes.append(np.stack(each, 1))
        # Dense bytes, independent of the score's sparse symbols.
        mark = {}
        key.extend(mark.setdefault(v.tobytes(), len(mark)) for v in pair)
        order.extend(which.tolist())
        lower = last
    same(np.array(order), np.arange(len(out['key'])))
    f = tuple(np.concatenate(z) for z in zip(*db, strict=True))
    separate = np.concatenate(eyes)
    gap(separate, out['each'], stats, 'each', 1.e-11)
    gap(f[0], out['tail'], stats, 'tail', 1.e-11)
    stats['measured_stereo_pairs'] += len(key)
    return f, separate, np.asarray(key)


def source_ids(raw, case, slots):
    i, rig, mode, arm, left, right, world = case
    result, fault = [], []
    for affected in [left, right]:
        take = np.zeros((len(i), 9), 'i1')
        keys = []
        for pos, tick in enumerate(slots[5:]):
            take[:, pos+5] = tick == np.array([5, 6, 8, 9])[affected]
            reverse = ((mode != 0) & (raw['flip'][i]-1 == pos)).astype(int)
            who = world.copy()
            is_foil = take[:, pos+5] == 1
            who[is_foil] = 2+arm[is_foil]
            keys.append(raw['link'][i, rig, reverse, who, tick-5])
        result.append(np.column_stack(keys))
        fault.append(take)
    return np.stack(result, -1), fault


def decide(state, entry, first, timing):
    old = recover_clock(state, entry, first, timing)[0]
    residual = axis(first)/axis(entry)*np.exp(-.375j*state[:, 2])
    d = abs(np.angle(residual**2))/2
    a, b = extrema(state, d, timing['C']).T
    choice = np.where(a > 1.e-9, True, np.where(b < -1.e-9, False, state[:, 0] >= 0.))
    simple = (state[:, 0] >= 0) & (d <= .175)
    return np.column_stack([np.zeros(len(d)), np.ones(len(d)), choice,
                            old[:, 5] == 5, old[:, 6] == 5, simple]).astype('i1')


def rates_and_network(x, rate, state, t, eyes, specs):
    # Unoriented increments via complex unit axes, H, K and J.
    z = axis(x[:, 4:])
    unit = (z/abs(z))**2
    reverse = state[:, 2] < 0
    unit[reverse] = unit[reverse].conj()
    ratio = [unit[:, 1:]/unit[:, :1], unit[:, 1:4]/unit[:, 4:], unit[:, 1:]/unit[:, :-1]]
    signals = rate[:, 4:]*np.where(reverse, -1, 1)[:, None, None]
    v = np.sort(signals[:, :, :8], axis=2)
    obs = np.column_stack([state[:, :2], abs(state[:, 2]), np.tile(t[5:8], (len(z), 1)),
                           *[b for q in ratio for b in (q.imag, q.real)],
                           signals[:, :, 8], .5*(v[:, :, 3]+v[:, :, 4])])
    signed = axis(eyes[:, :, 0])/axis(eyes[:, :, 1])
    contrast = np.sin(np.angle(signed))**2
    nets = [obs, np.column_stack([obs, contrast*0.]), np.column_stack([obs, contrast])]
    scores = []
    for u, params in zip(nets, specs, strict=True):
        normalized = (u-params['mean'])/params['scale']
        a, b, c, d = map(np.asarray, params['mlp'])
        h = np.tanh(np.einsum('ni,ih->nh', normalized, a)+b)
        scores.append((h*c).sum(1)+d[0])
    values = np.column_stack(scores)
    swap = (z[:, 4]*z[:, 0].conj()).real < 0
    return values, (values >= 0) ^ swap[:, None]


def geometry(x, eyes, late):
    """Closed-form samples from the two analytical motions, no integrator."""
    v = axis(x)
    sign = np.sign(np.angle((v[:, 2]/v[:, 1])**2))
    angle = np.angle(v[:, 5:]/v[:, 4:5])*sign[:, None]
    speed = ((angle[:, 3]+np.pi/2) % np.pi)/.983
    f, d = speed.clip(.65, 1.05), speed.clip(.8, 1.1)
    q = np.pi/1.864
    phase = []
    for s in (1, -1):
        m = s*np.pi/2+.233*f if late else np.full(len(x), s*.716*q)
        phase.append(np.column_stack([np.full(len(x), s*.358*q), m, s*np.pi/2+.608*f]))
    for s in (1, -1):
        m = .983*d+s*.216*q if late else .75*d
        phase.append(np.column_stack([.375*d, m, .983*d+s*.574*q]))
    theta = np.stack(phase, 1)
    observations = [angle[:, :3]] + [
        np.angle(axis(eyes[:, :, j])/v[:, 4:5])*sign[:, None] for j in range(2)]
    def delta(obs):
        return (.5*np.angle(np.exp(2j*(obs[:, None]-theta))))**2
    def two(arr):
        return arr.sum(2)-arr.max(2)
    single, left, right = map(delta, observations)
    energy = np.stack([two(single), two(left)+two(right),
                       (np.log(1.+2500*left)+np.log(1.+2500*right)).sum(2)], 1)
    ties = energy <= energy.min(2, keepdims=True)+1.e-12
    win = np.where(ties, np.arange(4), 9).min(2)
    return energy, (np.cos(angle[:, 3:4]) < 0) ^ (win % 2 == 0)


def thorough(centers, times, stats):
    """Check all paths, with the independent lens intersection calculation."""
    unique, inv = np.unique(centers.reshape(len(centers), -1), axis=0, return_inverse=True)
    x = unique.reshape(-1, 9, 2, 2)
    batches = []
    for begin in range(0, len(x), 384):
        piece = x[begin:begin+384]
        margin = Margin()
        with patch.object(geom, 'T', times):
            with patch.object(geom, 'primal', margin):
                codes, _, ok = rescreen(piece)
            if margin.retained:
                strict = rescreen(piece)[0]
                stats['strict_eye_differences'] += int((strict != codes).sum())
                stats['strict_eye_mask_changes'] += int((collapse(strict) != collapse(codes)).sum())
        assert ok.all()
        stats['eye_decimal_rechecks'] += margin.rechecks
        batches.append(codes)
    stats['eye_trajectories'] += len(unique)
    return np.concatenate(batches)[inv]


def collapse(codes):
    keep = (codes & 3) == 0
    return np.bitwise_or.reduce(np.where(keep, 1 << (np.arange(24) % 2), 0), 1)


def rankings(center, z, stamp, models, ids, i, r, original, k, approximate, stats):
    # Reuse a result only for exactly the same prefix and four tail pairs.
    _, take, inv = np.unique(np.column_stack([i, r, ids]), axis=0,
                             return_index=True, return_inverse=True)
    mask = original['native'][take, k]
    codes = original['fused_cuts'][take, k]
    usable = (mask > 0) & (mask < 4)
    if (~usable).any():
        empty = thorough(center[take[~usable]], stamp, stats)
        same(empty, codes[~usable])
        assert not collapse(empty).any()
    cached = np.broadcast_to(approximate[take, 1:2, None], (len(take), 2, 2)).copy()
    rows = np.flatnonzero(usable)
    for begin in range(0, len(rows), 384):
        pos = rows[begin:begin+384]
        ix = take[pos]
        address, bits, tests, base, strict, hard = dual_pass(center[ix], z[ix], stamp, models, stats)
        same(bits, mask[pos])
        same(tests, codes[pos])
        same(address, original['address'][ix, k])
        stats['strict_fused_differences'] += int((tests != strict).sum())
        stats['strict_ranking_changes'] += int((base[:, :2] != hard[:, :2]).sum())
        cached[pos] = base[:, :2]
    stats['fused_unique'] += len(take)
    stats['fused_unique_with_dp'] += len(rows)
    return cached[inv]


def inspect(raw, out, specs, models, stats):
    case = np.array(list(np.ndindex(DIM))).T
    i, r, mode, a, l, h, w = case
    n = len(i)
    states, prior = prefix(raw, out, models[-1], stats)
    fields, eyes, token = measure(raw, out, stats)
    memory = states[i, r]
    terms = []
    for k, slots in enumerate(SCHEDULES):
        stamp = TIME[slots]
        pair, fault = source_ids(raw, case, slots)
        ids = out['lookup'][k]
        same(pair, out['key'][ids])
        # Same paid history and identical seventh-slot decision for matched prefixes.
        if k == 0:
            clock = decide(memory, prior[0][i, r, 4], fields[0][ids[:, 0]], specs['timing'])
            stats['clock_decisions'] += clock.size
            same(clock, out['choice'])
        else:
            same(ids[:, 0], out['lookup'][0, :, 0])
        center, diff, info = (np.concatenate([p[i, r], t[ids]], 1)
                              for p, t in zip(prior, fields, strict=True))
        z = gauges(diff, info, raw['width'][i][:, slots], raw['polarity'][i][:, slots], models[0])
        idx = np.argsort(-abs(z[:, 5:, 8]), axis=1, kind='stable')[:, 0]
        same(idx, out['address'][:, k])
        bit = (mode != 0) & (raw['flip'][i] == idx+1)
        dual = eyes[ids[:, :3]]
        values, vote = rates_and_network(center, z, memory, stamp, dual, specs['heads'])
        gap(values, out['margins'][:, k], stats, 'network', 1.e-5)
        energy, solution = geometry(center, dual, k)
        gap(energy, out['energy'][:, k], stats, 'template', 1.e-9)
        original = rankings(center, z, stamp, models, ids, i, r, out, k, solution, stats)
        raw_picks = np.concatenate([original, np.repeat(np.column_stack([vote, solution])[:, :, None], 2, 2)], 1)
        same(raw_picks, out['raw'][:, k])
        both = np.full(n, 3)
        truth = None
        failure = np.zeros(n, bool)
        for eye in (0, 1):
            c = center.copy()
            c[:, 5:8] = dual[:, :, eye]
            code = thorough(c, stamp, stats)
            same(code, out['cuts'][:, k, eye])
            b = collapse(code)
            same(b, out['separate'][:, k, eye])
            both &= b
            y, ref, intended, err = labels(c, raw['actual'][i, w][:, slots], fault[eye])
            if truth is not None:
                same(y, truth)
            truth = y
            erased = ref & ((code & 3) != 0)
            failure |= erased.any(1) | (err > .02) | ~intended.any(1) | ((b & (1 << y)) == 0)
            stats['max_position'] = max(stats['max_position'], float(err.max()))
            stats['true_eye_paths'] += int(ref.sum())
            stats['erased_eye_paths'] += int(erased.sum())
        same(both == 0, out['alarm'][:, k])
        failure |= both == 0
        both[both == 0] = 3
        same(both, out['mask'][:, k])
        predicted = raw_picks.copy()
        predicted[both == 1] = 0
        predicted[both == 2] = 1
        same(predicted, out['policies'][:, k])
        failure |= ((both & (1 << truth)) == 0)
        stats['protected_failures'] += int(failure.sum())
        stats['conditional_answers'] += predicted.size
        stats['packets'] += n
        wrong = predicted != truth[:, None, None]
        two = np.where(bit[:, None], 19*wrong[:, :, 1]+wrong[:, :, 0],
                       19*wrong[:, :, 0]+wrong[:, :, 1])
        terms.append((two, token[ids], truth, failure))
    same(terms[0][2], terms[1][2])
    scores, aliases = [], []
    for c in clock.T:
        loss = np.where(c[:, None] > 0, terms[1][0], terms[0][0])
        observed = np.column_stack([c, np.where(c[:, None] > 0, terms[1][1], terms[0][1])])
        twins = (observed[::2] == observed[1::2]).all(1)
        assert ((loss[::2]+loss[1::2])[twins] == 20).all()
        scores.append(loss)
        aliases.append(twins)
    votes = np.stack(scores, 1)
    twins = np.stack(aliases, 1)
    # Sum without the scoring implementation's indexed additions.
    result = dict(loss=np.zeros((40, 2, 2, 6, 8), 'i8'), twins=np.zeros((40, 2, 2, 6), 'i8'))
    for arm, p in product(range(2), repeat=2):
        include = (a == arm) & ((l != h) == p)
        result['loss'][:, arm, p] = votes[include].reshape(40, -1, 6, 8).sum(1)
        result['twins'][:, arm, p] = twins[include[::2]].reshape(40, -1, 6).sum(1)
    result['failure'] = (terms[0][3] | terms[1][3]).reshape(40, -1).any(1)
    return result


def replay(lock, redo):
    group = verify(lock)
    sums = load(HERE/'groups.npz')
    models = load_models()
    spec = json.loads((ROOT/'model.json').read_bytes())
    trained = json.loads((HERE/'trained.json').read_bytes())
    spec['heads'] = [spec['reader'], trained['K'], trained['J']]
    grid = check()
    for name, data in group.items():
        same(sums[name], data)
    total = Counter()
    program = digest(REPO/'b4518d_audit.py')
    for j in range(10):
        dest = HERE/f'audit_{j:02d}.json'
        seal = dict(lock=lock, program=program, shard=j, scores=digest(HERE/'groups.npz'))
        if redo or not dest.exists():
            start = perf_counter()
            stats = Counter()
            part = slice(j*40, j*40+40)
            blocks = []
            for suffix in ['', 'T']:
                f, d = [load(HERE/f'{s}{suffix}_{j:02d}_raw.npz') for s in 'FD']
                motion(f, d, suffix)
                for tag, raw in [('F', f), ('D', d)]:
                    law = tag+suffix
                    for k, v in group.items():
                        same(raw[k], v[part])
                    counts = validate(raw, law, grid)
                    stats['nominal_images'] += counts['prefix_images']+counts['expanded_tail_images']
                    if tag == 'D':
                        stats['paused_inlets'] += 160
                        raw['entry'] = raw.pop('stop')
                    out = load(HERE/f'{law}_{j:02d}_out.npz')
                    blocks.append(inspect(raw, out, spec, models, stats))
                    print('DUAL_REPLAY', j, law, round(perf_counter()-start, 2), flush=True)
            for k in ['loss', 'twins', 'failure']:
                values = np.stack([x[k] for x in blocks])
                merged = values.any(0) if k == 'failure' else values.sum(0)
                same(sums[k][part], merged)
            record = {k:v.item() if isinstance(v, np.generic) else v for k, v in stats.items()}
            dump(dest, dict(**seal, measures=record))
        audit = json.loads(dest.read_bytes())
        values = audit.pop('measures')
        assert audit == seal
        for k, v in values.items():
            if k.startswith('max_'):
                total[k] = max(total[k], v)
            else:
                total[k] += v
    assert total['packets'] == 819200 and total['conditional_answers'] == 819200*16
    assert total['clock_decisions'] == 409600*6
    summary = json.loads((HERE/'summary.json').read_bytes())['all']
    for stat, k in [('true_eye_paths', 'paths'), ('erased_eye_paths', 'erased'),
                    ('protected_failures', 'failed'), ('packets', 'packets')]:
        assert total[stat] == summary[k]
    assert abs(total['max_position']-summary['max_error']) < 1.e-10
    dump(HERE/'audit.json', dict(lock=lock, program=program, totals=dict(total)))
    print('DUAL_VERIFIED', total['packets'], total['protected_failures'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    ap.add_argument('--redo', action='store_true', help='Recompute even verified shards')
    args = ap.parse_args()
    replay(args.lock, args.redo)
