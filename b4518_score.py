"""B45.18. Read committed predictions. No training, camera generation or learned inference imports."""
import argparse
import csv
import io
import json
from hashlib import sha256
import math
import numpy as np
from b4514_packets import references
from b4518_core import (ROOT, LAWS, RIGS, ARMS, SPLITS, SIZE, CLOCKS, BRIDGE,
                        SLOTS, READERS, EVENT, design_ids, check, require, digest, same,
                        scene, load, save, dump, parts, path, roster, feed, events)

REPORT = CLOCKS+['Informed']
SHAPE = (SIZE, 2, 2, 9)
SCENES = (64, 64, 16)
FAMILY = 68


def compare(best):
    """Exact preregistered order. Save both the alias and the actual selected clock."""
    rows = []
    for arm in ARMS[:2]:
        def add(a, b, clock, measure='error'):
            target = best[arm][b] if clock == '*' else clock
            rows.append(dict(index=len(rows), arm=arm, endpoint=measure, reader=a, clock='C',
                             against=b, reference=target, development=clock == '*'))
        for name in CLOCKS[:-1]:
            add('-', '-', name, 'twins')
        for reader in 'GBPK':
            add('H', reader, 'C')
        for reader in 'GBPKH':
            add('H', reader, '*')
        for reader in 'GB':
            add('P', reader, 'C')
        for reader in 'GBP':
            add(reader, reader, '*')
        for tag in ('Memory', 'Prefix', 'Phase', 'Rule'):
            add('H', 'H', tag)
    assert len(rows) == FAMILY
    return rows


def independent_choice(pred, law):
    n = int(np.prod(SHAPE))*2
    static = np.broadcast_to(np.arange(10), (n, 10))
    teacher = np.full((n, 1), BRIDGE[int(law[0] == 'D')])
    value = np.column_stack([static, pred['clock'].reshape(n, 7), teacher])
    assert value.shape == (n, len(REPORT)) and np.isin(value, range(10)).all()
    return value


def label(raw, pred):
    i, rig, mode, event, world = roster()
    optical = []
    poses = []
    faults = []
    for slots in SLOTS:
        address = feed(raw['link'], raw['flip'], i, rig, mode, event, world, slots)
        optical.append(address)
        poses.append(raw['actual'][i, world][:, slots])
        trigger = np.where(event == 8, raw['legacy'][i], EVENT[event])
        faults.append((5+trigger[:, None]) == slots)
    address = np.stack(optical, axis=1)
    # Frame IDs are a lossless intern table. An independent audit checks actual image bytes.
    twins = (address[::2] == address[1::2]).all(-1)
    center = np.concatenate([np.repeat(pred['prefix'][i, rig, None], 10, axis=1),
                             pred['tail'][address]], axis=2)
    y = references(dict(center=center.reshape(-1, 9, 2, 2),
                        actual=np.stack(poses, axis=1).reshape(-1, 9, 2, 2),
                        rotation=np.stack(faults, axis=1).reshape(-1, 9),
                        envelope=raw['envelope'][i].repeat(10, 0)))
    meta = {k:v.reshape(len(i), 10, *v.shape[1:]) for k, v in y.items()}
    query = pred['address'].reshape(len(i), 10)
    status = ((mode == 1)[:, None] & (raw['flip'][i, None] == query+1))
    actions = pred['policies'].reshape(len(i), 10, 5, 2)
    truth = meta['truth']
    # If this invariant fails, no pair may silently drop out of the forced denominators.
    assert (truth[::2] != truth[1::2]).all() and np.isin(truth, [0, 1]).all()
    for x in (query, status, actions):
        same(x[::2][twins], x[1::2][twins])
    wrong = actions != truth[..., None, None]
    correct_bit = np.where(status[..., None], wrong[..., 1], wrong[..., 0])
    false_bit = np.where(status[..., None], wrong[..., 0], wrong[..., 1])
    loss = 19*correct_bit.astype('i2')+false_bit
    valid = (pred['cuts'].reshape(len(i), 10, 24) & 3) == 0
    mask = pred['mask'].reshape(len(i), 10)
    same(mask, valid[..., ::2].any(-1).astype(int)+2*valid[..., 1::2].any(-1))
    failures = dict(invalid=meta['bad_input'] | ~pred['available'].reshape(len(i), 10),
                    empty=mask == 0, excluded=(mask & (1 << truth)) == 0,
                    removed=(meta['true_paths'] & ~valid).sum(-1),
                    outside=((mask[..., None, None] & (1 << actions)) == 0).sum((-2, -1)))
    check = dict(**failures, true_paths=meta['true_paths'].sum(-1), dual=mask == 3,
                 max_error=meta['max_error'])
    check['failure'] = np.stack(list(failures.values())).any(0)
    return twins, loss, check, status, correct_bit, false_bit


def block(raw, pred, law):
    twins, loss, safety, status, correct_bit, false_bit = label(raw, pred)
    choice = independent_choice(pred, law)
    n = len(choice)
    idx = np.arange(n)[:, None], choice
    twin = ((choice[::2] == choice[1::2]) & twins[np.arange(n//2)[:, None], choice[::2]])
    def pairs(value):
        x = value[idx].astype('i2')
        return x[::2]+x[1::2]
    expected = pairs(loss)
    assert (expected[twin] == 20).all()
    correct, flipped = pairs(correct_bit), pairs(false_bit)
    same(expected, 19*correct+flipped)
    each = dict(twins=twin, loss=expected, correct=correct, flipped=flipped,
                query=pairs(status), dual=pairs(safety['dual']),
                diverge=choice[::2] != choice[1::2], early=pairs(np.broadcast_to(
                    np.arange(10) == BRIDGE[0], (n, 10))))
    each = {k:v.reshape(*SHAPE, *v.shape[1:]) for k, v in each.items()}
    physical = {k:v.reshape(*SHAPE, 2, 10) for k, v in safety.items()}
    return each, physical


def summarize(split):
    n = SPLITS[split]
    keep = design_ids(split)[1] if split == 'test' else np.ones(n, bool)
    profile, audit = [], []
    safety = np.zeros(n, bool)
    totals = {}
    for law in LAWS:
        chunks, checks = [], []
        for l, j in parts(split):
            if law != l:
                continue
            pack, physical = block(scene(split, law, j), load(path(split, law, j, 'out')), law)
            chunks.append(pack)
            checks.append(physical)
        one = {k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
        check = {k:np.concatenate([a[k] for a in checks]) for k in checks[0]}
        safety |= check['failure'].any((1, 2, 3, 4, 5))
        for b, arm in enumerate(ARMS):
            window = events(arm)
            for k, v in one.items():
                a = v[:, :, :, window].sum((1, 2, 3), dtype='i4')
                if k not in totals:
                    totals[k] = np.zeros((3, *a.shape), 'i4')
                totals[k][b] += a
            for r, rig in enumerate(RIGS):
                for m, mode in enumerate(('normal', 'single')):
                    index = (keep, r, m, window)
                    info = dict(arm=arm, law=law, rig=rig, execution=mode)
                    q = {k:v[index].sum((0, 1), dtype='i8') for k, v in one.items()}
                    count = int(one['twins'][index].shape[1]*keep.sum())*2
                    for c, clock in enumerate(REPORT):
                        for d, reader in enumerate(READERS):
                            profile.append(dict(**info, clock=clock, reader=reader, n=count,
                                twins=int(q['twins'][c]), expected20=int(q['loss'][c, d]),
                                accurate=int(q['correct'][c, d]), inaccurate=int(q['flipped'][c, d]),
                                query_true=int(q['query'][c]), dual=int(q['dual'][c]),
                                diverged=int(q['diverge'][c]), early=int(q['early'][c])))
                    for rel in ('all', 'release'):
                        selection = (slice(None) if rel == 'all' else keep, r, m, window)
                        a = {k:v[selection] for k, v in check.items()}
                        agg = {k:int(v.sum()) for k, v in a.items() if k not in ('max_error', 'failure')}
                        audit.append(dict(**info, population=rel, n=a['failure'].size,
                                          groups=int(a['failure'].any((1, 2, 3)).sum()),
                                          max_error=float(a['max_error'].max()), **agg))
        print('SCORED', split, law, flush=True)
    totals.update(keep=keep, safety=safety, seed=design_ids(split)[0])
    return totals, profile, audit


def development():
    check()
    if (ROOT/'train.json').exists():
        raise FileExistsError('Development choices already sealed')
    totals, _, _ = summarize('dev')
    dev = {}
    best = {}
    for j, arm in enumerate(ARMS[:2]):
        scores = totals['loss'][j].sum(0)
        choices = scores[:16].argmin(0)
        best[arm] = {reader:CLOCKS[c] for reader, c in zip(READERS, choices, strict=True)}
        dev[arm] = dict(clocks=REPORT, readers=READERS, error20=scores.tolist(),
                        twins=totals['twins'][j].sum(0).tolist(), decisions=SPLITS['dev']*128)
    dump(ROOT/'develop.json', dict(data=dev, best=best, invalid_groups=int(totals['safety'].sum())))
    dump(ROOT/'compare.json', compare(best))
    print('PRESELECTED', best, 'failed', int(totals['safety'].sum()), flush=True)


def csv_file(name, rows):
    buff = io.StringIO()
    writer = csv.DictWriter(buff, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    value = buff.getvalue().encode()
    p = ROOT/name
    if not p.exists():
        with p.open('xb') as f:
            f.write(value)
    assert p.read_bytes() == value, name


def stable(x):
    return sha256(np.ascontiguousarray(x, dtype='<i4').tobytes()).hexdigest()


def contrast(delta, index, units):
    n = len(delta)
    assert n == 864 and units in (64, 128*20)
    plus = int((delta > 0).sum())
    minus = int((delta < 0).sum())
    m = plus+minus
    tail = min(2**m, 2*sum(math.comb(m, k) for k in range(min(plus, minus)+1)))
    rng = np.random.PCG64([451804, index])
    low = (1 << 64) % n
    totals = []
    for _ in range(40):
        need = 500*n
        chunks = []
        while need:
            values = rng.random_raw(need)
            slots = values[values >= low] % n
            chunks.append(slots)
            need -= len(slots)
        draw = np.concatenate(chunks).reshape(500, n)
        totals.append(delta[draw].sum(1, dtype='i8'))
    ordered = np.sort(np.concatenate(totals))
    lo, hi = int(ordered[499]), int(ordered[19499])
    total = int(delta.sum())
    verdict = 'unresolved'
    if tail*20*FAMILY < 2**m:
        if lo > 0 and total > 0 and plus > minus:
            verdict = 'better'
        if hi < 0 and total < 0 and plus < minus:
            verdict = 'worse'
    scale = 100/(n*units)
    return dict(denominator=n*units, net=total, lower=lo, upper=hi, gain_pp=total*scale,
                lower_pp=lo*scale, upper_pp=hi*scale, wins=plus, losses=minus, ties=n-m,
                p=tail/(2**m), verdict=verdict, delta_sha256=stable(delta),
                bootstrap_sha256=stable(ordered))


def results(totals, tests):
    keep = totals['keep']
    assert len(keep) == 960 and keep.sum() == 864
    for j, arm in enumerate(ARMS):
        total = totals['loss'][j, keep]
        same(total, 19*totals['correct'][j, keep]+totals['flipped'][j, keep])
        assert (total >= 20*totals['twins'][j, keep, :, None]).all()
        assert (total <= SCENES[j]*2*20).all()
    rows = []
    for item in tests:
        j = ARMS.index(item['arm'])
        def loss(clock, reader):
            t = REPORT.index(clock)
            if reader == '-':
                return totals['twins'][j, keep, t]
            return totals['loss'][j, keep, t, READERS.index(reader)]
        delta = loss(item['reference'], item['against'])-loss(item['clock'], item['reader'])
        rows.append(dict(**item, **contrast(delta, item['index'],
                                           64 if item['endpoint'] == 'twins' else 2560)))
    return rows


def matrix(totals):
    rows = []
    keep = totals['keep']
    for j, arm in enumerate(ARMS):
        p = int(keep.sum())*SCENES[j]
        q = {k:v[j, keep].sum(0) for k, v in totals.items() if v.ndim >= 3}
        for i, clock in enumerate(REPORT):
            t = int(q['twins'][i])
            for k, reader in enumerate(READERS):
                loss = int(q['loss'][i, k])
                rows.append(dict(arm=arm, clock=clock, reader=reader, pairs=p, twins=t,
                                 twin_pct=100*t/p, lower_error_pct=50*t/p, n=p*2,
                                 expected20=loss, expected=loss/20, error_pct=100*loss/(40*p),
                                 residual20=loss-20*t, accurate=int(q['correct'][i, k]),
                                 inaccurate=int(q['flipped'][i, k]), dual=int(q['dual'][i]),
                                 query_true=int(q['query'][i]), early=int(q['early'][i]),
                                 diverged=int(q['diverge'][i])))
    return rows


def final(lock):
    assert require('bound') == lock and len(lock) == 64
    dev = json.loads((ROOT/'develop.json').read_bytes())
    tests = json.loads((ROOT/'compare.json').read_bytes())
    assert tests == compare(dev['best'])
    totals, profile, safety = summarize('test')
    path_groups = ROOT/'groups.npz'
    if not path_groups.exists():
        save(path_groups, **totals)
    with np.load(path_groups) as f:
        assert set(f) == set(totals)
        for k, v in totals.items():
            same(v, f[k])
    rows = results(totals, tests)
    csv_file('retention.csv', safety)
    csv_file('conditions.csv', profile)
    csv_file('results.csv', matrix(totals))
    csv_file('contrasts.csv', rows)
    n = int(totals['keep'].sum())
    fail = int(totals['safety'].sum())
    limit = -math.expm1(math.log(.05)/n) if fail == 0 else None
    passed = fail == 0 and limit < .01
    goals = {'static':range(10), 'old':(10,), 'memory':(11,), 'fisher':(12,),
             'rule':(13,), 'prefix':(14,), 'phase':(15,), 'specified':(16, 17, 20, 21),
             'readout_vs_ridge':(19,), 'timing_for_H':(24,), 'timing_for_G':(27,),
             'timing_for_B':(28,), 'timing_for_P':(29,)}
    claims = {goal:passed and all(rows[k+offset]['verdict'] == 'better'
              for offset in (0, 34) for k in indices) for goal, indices in goals.items()}
    files = ['groups.npz', 'retention.csv', 'conditions.csv', 'results.csv', 'contrasts.csv']
    answer = dict(manifest=lock, failed_groups=fail, released_groups=n, passed=passed,
                  failed_released=int(totals['safety'][totals['keep']].sum()),
                  group_upper95=limit, joint_decisions=claims, comparisons=len(rows),
                  sha256={f:digest(ROOT/f) for f in files})
    dump(ROOT/'summary.json', answer)
    print('B4518_RESULTS', json.dumps(answer), flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['dev', 'test'])
    parser.add_argument('--lock')
    args = parser.parse_args()
    if args.action == 'dev':
        development()
    else:
        final(args.lock)
