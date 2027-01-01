"""Independent B45.19c audit. Do not import this experiment's model, design or scorer."""
import argparse
from collections import Counter
import csv
from functools import partial
from itertools import product
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np

from b4518_core import ROOT, REPO, digest, check, load, dump, same
import b4518_optics as optics
import b4518d_audit as review
import b4519_check as risk
import b4519b_check as role

HERE = ROOT/'trust'
LAWS = ['F', 'L', 'R', 'FT', 'LT', 'RT']
HEADS = [*role.HEAD, 'D', 'Mix']
CLOCKS = ['014', '034', 'I', 'Z', 'D6', 'A6']
TYPES = ['OO', 'PP', 'OP', 'PO']
I, R, M, ARM, L, H, W = risk.CASE
ROW = np.arange(len(I))


def trajectory(raw, i, law):
    """Rebuild both clean worlds and the two independently rotated banks in complex form."""
    r, angle, sign, first, u, v, mx, my, dx, dy = raw['parameters'][i]
    rate = np.pi/1.864
    assert 2*r >= .14 and rate*r+abs(dx+1j*dy) <= .16
    assert u*(1+.017*1.5/.16) < rate and 6*.017*u/.16**2 < 100*rate
    optics.close([r*rate+abs(dx+1j*dy), 2*r, r*np.hypot(100*rate, rate**2),
                  rate, 100*rate], raw['envelope'][i], 1.e-12)
    t = optics.TIME[:, None]+raw['width'][i, :, None]*optics.TICKS
    tau = np.clip((-.04-t)/.16, 0., 1.)
    prev = -u*(role.rise(-.012-t)+.017*tau**2*(3-2*tau))
    advance, split = role.phases(t, law[0], u, v)
    optics.close(split[-1], np.pi/2)
    center = mx+1j*my+t*(dx+1j*dy)
    direction = np.array([first, -first])[:, None, None]
    pointer = r*np.exp(1j*(angle+sign*(prev+advance+direction*split)))
    observed = raw['actual'][i]
    optics.close(observed[..., 0]+1j*observed[..., 1],
                 np.stack([center+pointer, center-pointer], -1)[:, :, 4])
    rng = np.random.default_rng([451906, int(raw['seed'][i])])
    offsets = rng.choice([-1., 1.], 8)*rng.uniform(.008, .105, 8)
    same(offsets.reshape(2, 4), raw['offset'][i])
    branches = [pointer]
    for delta in np.split(offsets, 2):
        altered = pointer.copy()
        for j, value in zip([5, 6, 8, 9], delta, strict=True):
            altered[:, j] *= np.exp(1j*value)
        branches.append(altered)
    z = np.concatenate(branches)
    moved = center+(raw['jitter'][i, :, 0]+1j*raw['jitter'][i, :, 1])[:, None]
    return np.stack([moved+z, moved-z], -1)


def sources(block, raw, case, slots):
    i, rig, mode, arm, left, right, world = case
    result, invalid = [], []
    for eye, mark in enumerate((left, right)):
        flip = arm == (block if eye else 0)
        changed = np.where(flip, 1-world, world)+(4 if eye else 2)
        at = np.array([5, 6, 8, 9])[mark, None] == np.asarray(slots)[None]
        which = np.where(at[:, 5:], changed[:, None], world[:, None])
        polarity = (mode[:, None] != 0) & (raw['flip'][i, None] == np.arange(1, 5))
        result.append(raw['link'][i[:, None], rig[:, None], polarity.astype(int), which,
                                  np.asarray(slots)[None, 5:]-5])
        invalid.append(at.astype('i1'))
    return np.stack(result, -1), invalid


def check_timing(out, stats):
    x = out['turn']
    speed = np.abs(out['state'][I, R, 2]).clip(.80, 1.1)
    target = np.pi*(.375-.017)/1.864

    def density(d):
        return 50/(np.pi*(1+(50*d)**2))

    def convolved(d):
        # atan2 of endpoint differences avoids subtracting nearly equal CDFs.
        val = 0.
        for sign in (1, -1):
            x, y = 50*(.105+sign*d), 50*(.008+sign*d)
            val += np.arctan2(x-y, 1+x*y)
        return val/(.194*np.pi)

    def pair(mu):
        return density(x[:, 0]-mu)*density(x[:, 1]-mu)

    late = pair(.358*(.686+.12*speed))+pair(.358*(1.4575+.15*speed))
    phase = (pair(target)+pair(-target))*.5
    marginal = (convolved(x-target)+convolved(x+target))*.5
    danger = marginal[:, 0]*marginal[:, 1]
    review.gap(np.array([phase, danger, late]).T, out['likelihood'], stats, 'weights', 1.e-9)
    clocks = np.column_stack([I < 0, I >= 0, out['choice'][:, 11], (x.min(1) >= 0),
                              phase < late, danger < late]).astype(int)
    same(clocks, out['timings'])
    stats['timings'] += clocks.size
    return clocks


def check_added(out, k, stats):
    s = np.sign(out['state'][I, R, 2:3])
    ids = out['lookup'][k]
    base = review.axis(out['prefix'][I, R, 4])[:, None]
    end = review.axis(out['tail'][ids[:, -1]])[:, None]
    axes = review.axis(out['each'][ids[:, :3]])
    def diff(a, b):
        return s*np.angle((a/b)**2)/2
    mid = diff(end, axes[:, 1]) if k else diff(axes[:, 1], base)
    both = abs(mid).sum(1) >= 2.
    second = both == bool(k)
    same(second, out['stages'][:, k, 1])
    agree = second == out['stages'][:, k, 0]
    near = np.where(second[:, None], diff(end, axes[:, 2]), diff(axes[:, 0], base))
    clash = np.all(np.sign(near) == -np.sign(mid), axis=1)
    layer = np.where(agree, np.where(both, 3-clash.astype(int), 1), 0)
    same(layer, out['layer'][:, k])
    v, r = out['extra'][:, k, 2], out['extra'][:, k, 7]
    copy = v.copy()
    copy[agree & ~both] = r[agree & ~both]
    excess = abs(near)-np.pi*.358/1.864
    adjust = ~both & (out['mask'][:, k] == 3) & (np.sign(near).sum(1) != 0)
    adjusted = np.where(adjust & (abs(excess).min(1) > .02), 1-v, v)
    added = np.stack([adjusted, copy], 1)
    same(added, out['added'][:, k])
    assert (out['mask'][:, k, None] & (1 << added)).all()
    stats['new_answers'] += added.size
    return added, layer


def one_block(raw, out, block, data, base, models, selector, spec, stats, law, pixels):
    with patch.object(risk, 'source_ids', partial(sources, block)):
        ref, bad, truth, _ = risk.all_results(raw, out, base, models, selector, stats)
    for k in ['n', 'late', 'dual', 'fallback']:
        same(data[k][..., :3], ref[k][..., [0, 1, 11]])
    same(data['loss'][..., :3, :8], ref['loss'][:, :, :, [0, 1, 11]])
    prior = {k:v[:, :, :, :3] for k, v in data.items()}
    prior['loss'] = prior['loss'][..., :16]
    role.confirm(out, raw, law, spec, truth, prior, stats)
    clocks = check_timing(out, stats)
    records = []
    for k in (0, 1):
        more, layer = check_added(out, k, stats)
        bit = (M > 0) & (raw['flip'][I] == out['address'][:, k]+1)
        losses = np.zeros((len(I), 18), 'i4')
        for h, weight in [(bit, 19), (~bit, 1)]:
            all_pred = np.column_stack([out['policies'][ROW, k, :, h.astype(int)],
                                        out['extra'][:, k], more])
            losses += weight*(all_pred != truth[:, None])
        score = np.column_stack([out['margins'][:, k, 2], out['values'][:, k, 2],
                                 out['values'][:, k, 5]])
        high = 1/(1+np.exp(-np.abs(score))) >= .95
        layers = np.eye(4, dtype=bool)[layer]
        packet = dict(loss=losses, layer_n=layers, dual=out['mask'][:, k] == 3,
                      fallback=~np.isin(out['native'][:, k], [1, 2, 3]),
                      routing=out['stages'][:, k] != (law[0] != 'F'), high=high,
                      high_wrong=high & (losses[:, [4, 12, 15]] > 0),
                      layer_loss=layers[:, :, None]*losses[:, [10, 15, 16, 17]][:, None])
        records.append(packet)
    for j, c in enumerate(clocks.T):
        for key in records[0]:
            picked = records[0][key].copy()
            picked[c == 1] = records[1][key][c == 1]
            same(role.grouped(picked), data[key][:, :, :, j])
        for key, v in [('n', I >= 0), ('late', c), ('vs_I', c != clocks[:, 2])]:
            same(role.grouped(v), data[key][:, :, :, j])
    observed = np.stack([pixels[sources(block, raw, risk.CASE, slots)[0], [0, 1]]
                         for slots in review.SCHEDULES], 1)
    return bad, (truth, clocks, observed)


def pixel_check(items, expected, law, stats):
    """Independent per-group dense-pixel dictionaries with no hidden source labels."""
    y, times, words = [np.concatenate(x) for x in zip(*items, strict=True)]
    background = np.tile(4*I+2*R+M, 2)
    phase = int(law[0] != 'F')
    double = np.tile((L == 3*phase) & (H == 3*phase), 2)
    ids = np.arange(len(y))
    for j, c in enumerate(times.T):
        # Encode the eight tail planes into a byte key. Dense identities are
        # interned separately within each group by risk.symbols.
        keys = np.column_stack([background, c, words[ids, c].reshape(-1, 8)]).astype('<i4')
        bank = {}
        for k, label in zip(keys, y.astype(int), strict=True):
            pair = bank.setdefault(k.tobytes(), [0, 0])
            pair[label] += 1
        result = np.zeros((40, 6), int)
        for key, (a, b) in bank.items():
            g = int.from_bytes(key[:4], 'little')//4
            result[g, 0] += 1
            if a and b:
                result[g, 1] += a+b
                result[g, 2] += (a+b)*(a == b)
                result[g, 3] += min(a, b)
        for group in range(40):
            pick = (background//4 == group) & (c != phase)
            result[group, 4] = (pick & double).sum()
            result[group, 5] = pick.sum()
        # row order ends arm, left, right, world. Complement arm and world.
        which = ids[double & (c != phase)]
        other = which ^ 33
        same(keys[which], keys[other])
        same(y[which], 1-y[other])
        same(result, expected[:, j])
        stats['pixel_cells'] += len(bank)
        stats['witness_rows'] += len(which)
        stats['pixel_rows'] += len(y)


def tables(g, record):
    """Read every public row back from independent slices of the source totals."""
    saved = {}
    for name in ('results', 'layers', 'bounds', 'safety'):
        with (HERE/(name+'.csv')).open(encoding='utf8', newline='') as f:
            saved[name] = list(csv.DictReader(f))
    assert [len(saved[k]) for k in saved] == [6480, 1440, 24, 72]
    for name in ('results', 'layers', 'bounds'):
        seen = set()
        for item in saved[name]:
            a, k = item['motion'], CLOCKS.index(item['clock'])
            laws = [j for j in range(6) if a == 'All' or LAWS[j].startswith(a)]
            if name == 'bounds':
                totals = g['bounds'][g['keep']][:, laws, k].sum((0, 1))
                same(totals, [int(item[field]) for field in record['bounds']])
                assert int(item['n']) == 55296*len(laws)
                seen.add((a, k))
                continue
            arm, panel = item['arm'], item['panel']
            arms = list(range(4)) if arm == 'All' else [TYPES.index(arm)]
            sides = [0, 1] if panel == 'All' else [['S', 'A'].index(panel)]

            def total(key, *pos):
                x = g[key][(slice(None),)*4+(k, *pos)]
                return x[np.ix_(g['keep'], laws, arms, sides)].sum()
            n = int(item['n'])
            if name == 'results':
                h = HEADS.index(item['reader'])
                wrong = total('loss', h)
                assert wrong == int(item['wrong20']) and 5*wrong/n == float(item['pct'])
                for key in ['n', 'late', 'vs_I', 'dual', 'fallback']:
                    assert total(key) == int(item[key])
                for key in ['high', 'high_wrong']:
                    if h in (4, 12, 15):
                        assert int(item[key]) == total(key, [4, 12, 15].index(h))
                    else:
                        assert item[key] == ''
            else:
                h = record['layers'].index(item['layer'])
                assert n == total('layer_n', h)
                for col, label in enumerate(['V', 'Rnet', 'D', 'Mix']):
                    assert int(item[label])*20 == total('layer_loss', h, col)
            seen.add((a, k, arm, panel, h))
        assert len(seen) == len(saved[name])
    for group in ['all', 'released']:
        values = [row for row in saved['safety'] if row['subset'] == group]
        assert len(values) == 36
        for key in ['alarm', 'outside', 'failed', 'invalid', 'excluded', 'erased', 'paths', 'packets']:
            assert sum(int(row[key]) for row in values) == record[group][key]
        assert max(float(row['max_error']) for row in values) == record[group]['max_error']
    return {k:len(v) for k, v in saved.items()}


def verify(lock, redo):
    if not __debug__ or digest(HERE/'bound.json') != lock:
        raise ValueError('A specific published lock and enabled assertions are required')
    manifest = json.loads((HERE/'bound.json').read_bytes())
    for name, h in manifest.items():
        assert digest(REPO/name) == h, name
    record = json.loads((HERE/'summary.json').read_bytes())
    g = load(HERE/'groups.npz')
    assert record['lock'] == lock and record['heads'] == HEADS and record['clocks'] == CLOCKS
    assert record['arms'] == TYPES and record['laws'] == LAWS
    for key, v in load(HERE/'design.npz').items():
        same(g[key], v)
    for j in range(6):
        part = slice(j*20, (j+1)*20)
        same(g['seed'][part], 1482200000+100*j+np.random.default_rng([451801, 11, j]).permutation(20))
        same(g['keep'][part], np.random.default_rng([451802, 11, j]).permutation(20) < 18)
    sizes = tables(g, record)
    print('TRUST_TABLES', sizes, flush=True)
    models, grid = review.load_models(), check()
    base = json.loads((ROOT/'model.json').read_bytes())
    dual = json.loads((ROOT/'dual/trained.json').read_bytes())
    base['heads'] = [base['reader'], dual['K'], dual['J']]
    selector = json.loads((ROOT/'risk/selector.json').read_bytes())
    spec = json.loads((ROOT/'role/trained.json').read_bytes())
    overall = Counter()
    for j in range(3):
        for num, law in enumerate(LAWS):
            path = HERE/f'audit_{j:02d}_{law}.json'
            seal = dict(lock=lock, groups=digest(HERE/'groups.npz'), shard=j, law=law,
                        auditor=digest(REPO/'b4519c_check.py'))
            if redo or not path.exists():
                t = perf_counter()
                part = slice(j*40, (j+1)*40)
                stats = Counter()
                raw = load(HERE/f'{law}_{j:02d}_raw.npz')
                for key in ['seed', 'keep', 'flip']:
                    same(raw[key], g[key][part])
                with patch.object(optics, 'poses', trajectory):
                    report = optics.validate(raw, law, grid)
                stats['images'] += report['prefix_images']+report['expanded_tail_images']
                pixels = risk.symbols([raw])[0]
                issues, items = [], []
                for block, key in enumerate(('same', 'cross')):
                    out = load(HERE/f'{law}_{j:02d}_{key}.npz')
                    data = {k:v[part, num, block*2:block*2+2] for k, v in g.items()
                            if k not in ('seed', 'keep', 'flip', 'bounds', 'failure')}
                    bad, item = one_block(raw, out, block, data, base, models, selector, spec,
                                          stats, law, pixels)
                    issues.append(bad)
                    items.append(item)
                pixel_check(items, g['bounds'][part, num], law, stats)
                report = {k:v.item() if isinstance(v, np.generic) else v for k, v in stats.items()}
                dump(path, dict(**seal, stats=report, failures=np.logical_or.reduce(issues).tolist()))
                print('TRUST_AUDIT', j, law, round(perf_counter()-t, 2), flush=True)
            stored = json.loads(path.read_bytes())
            vals, failures = stored.pop('stats'), stored.pop('failures')
            assert stored == seal
            if not num:
                block_bad = np.zeros(40, bool)
            block_bad |= failures
            for key, value in vals.items():
                if key.startswith('max_'):
                    overall[key] = max(overall[key], value)
                else:
                    overall[key] += value
        same(block_bad, g['failure'][j*40:j*40+40])
    assert overall['images'] == 216000
    assert overall['packets'] == 737280 and overall['extra_readouts'] == 737280*8
    assert overall['timings'] == overall['pixel_rows'] == 368640*6
    assert overall['new_answers'] == 737280*2 and overall['conditional_answers'] == 737280*16
    for a, b in [('packets', 'packets'), ('protected_failures', 'failed'),
                 ('true_eye_paths', 'paths'), ('erased_eye_paths', 'erased')]:
        assert overall[a] == record['all'][b]
    assert abs(overall['max_position']-record['all']['max_error']) < 1.e-10
    dump(HERE/'audit.json', dict(lock=lock, totals=dict(overall), tables=sizes))
    print('TRUST_VERIFIED', overall['packets'], overall['pixel_rows'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    ap.add_argument('--redo', action='store_true')
    args = ap.parse_args()
    verify(args.lock, args.redo)
