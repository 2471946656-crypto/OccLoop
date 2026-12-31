"""Read the locked B45.18b predictions. Never train or choose thresholds here."""
import argparse
import csv
import io
import json
from itertools import product
import numpy as np
from b4514_packets import references
from b4518_core import ROOT, REPO, LAWS, digest, dump, save, load, same, feed
from b4518d_design import paths
from b4518d_eyes import HERE, MENU, SHAPE, CLOCKS, READERS
from b4518d_stats import comparisons


def table(name, rows):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    file = HERE/name
    content = stream.getvalue().encode('utf8')
    if not file.exists():
        with file.open('xb') as f:
            f.write(content)
    assert file.read_bytes() == content, file


def bank(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    ledger = json.loads((HERE/'bound.json').read_bytes())
    for path, expected in ledger.items():
        assert digest(REPO/path) == expected, path
    for law, j in product(LAWS, range(10)):
        for p in paths(law, j):
            assert p.relative_to(REPO).as_posix() in ledger
    group = load(HERE/'design.npz')
    assert len(set(group['seed'])) == 400 and group['keep'].sum() == 360
    return group


def symbols(raw):
    """Exact sparse pixel tuples for each side, not bank indices or fuzzy hashes."""
    counts = raw['counts'].ravel().astype('i8')
    start = np.r_[0, counts.cumsum()]
    addr = raw['index'].astype('i4')
    bright = raw['pixels']
    row = np.repeat(np.arange(len(counts)), counts)
    assert (bright > 0).all() and bright.dtype == np.uint8
    assert len(bright) == len(addr) == start[-1]
    assert addr.min() >= 0 and addr.max() < 19200 and (np.diff(19200*row+addr) > 0).all()
    book, ids = {}, []
    for begin, end in zip(start[:-1], start[1:], strict=True):
        code = addr[begin:end].tobytes(), bright[begin:end].tobytes()
        ids.append(book.setdefault(code, len(book)))
    return np.array(ids).reshape(-1, 2)


def group_sum(a, case):
    # Trial order is group, rig, execution, arm, left, right, world.
    i, _, _, arm, l, r, _ = case
    slot = 4*i+2*arm+(l != r)
    result = np.zeros((160, *a.shape[1:]), 'i4')
    np.add.at(result, slot, a.astype('i4'))
    return result.reshape(40, 2, 2, *a.shape[1:])


def from_cuts(codes):
    valid = codes % 4 == 0
    return valid[..., ::2].any(-1).astype('i1')+2*valid[..., 1::2].any(-1).astype('i1')


def screen(raw, out, case, k, planes):
    i, r, m, a, l, h, w = case
    n = len(i)
    slots = MENU[k]
    ids = out['lookup'][k]
    index = out['key'][ids]
    tail = out['tail'][ids]
    sides = out['each'][ids[:, :3]]
    mid = np.concatenate([out['prefix'][i, r], tail], 1)
    actual = raw['actual'][i, w][:, slots]
    ok, reference, gone, position = [], [], [], []
    caught = []
    bits = out['separate'][:, k]
    codes = out['cuts'][:, k]
    exact = []
    for eye, event in enumerate((l, h)):
        local = feed(raw['link'], raw['flip'], i, r, m, a*4+event, w, slots)
        same(index[:, :, eye], local)
        exact.append(planes[local, eye])
        physical = np.array([5, 6, 8, 9])[event]
        fault = (physical[:, None] == slots).astype('i1')
        caught.append(fault.any(1))
        centers = mid.copy()
        centers[:, 5:8] = sides[:, :, eye]
        result = references(dict(center=centers, actual=actual, rotation=fault,
                                 envelope=raw['envelope'][i]))
        if eye:
            same(y, result['truth'])
        y = result['truth']
        valid = codes[:, eye] % 4 == 0
        b = bits[:, eye]
        same(b[b != 4], from_cuts(codes[:, eye])[b != 4])
        missing = (result['true_paths'] & ~valid).sum(1)
        ok.append(~result['bad_input'] & np.isin(b, [1, 2, 3]) & (missing == 0) &
                  ((b & (1 << y)) != 0))
        reference.append(result['true_paths'].sum(1))
        gone.append(missing)
        position.append(result['max_error'])
    assert np.isin(y, [0, 1]).all() and (y[::2] != y[1::2]).all()
    old = out['native'][:, k]
    same(old[old != 4], from_cuts(out['fused_cuts'][:, k])[old != 4])
    native_ok = np.isin(old, [1, 2, 3])
    both = np.bitwise_and.reduce(bits, axis=1)
    alarm = (both == 0) | (~np.isin(bits, [1, 2, 3])).any(1)
    mask = out['mask'][:, k]
    same(mask, np.where(alarm, 3, both))
    same(alarm, out['alarm'][:, k])
    reply = out['policies'][:, k]
    unmasked = out['raw'][:, k]
    same(reply, np.where(mask[:, None, None] == 3, unmasked, (mask[:, None, None] == 2)))
    assert np.isin(reply, [0, 1]).all()
    same(reply[:, 1:, 0], reply[:, 1:, 1])
    same(reply[~native_ok, 0], reply[~native_ok, 6])
    same(reply[~native_ok, 1], reply[~native_ok, 6])
    veto = (mask & (1 << y)) == 0
    outside = ((mask[:, None, None] & (1 << reply)) == 0).sum((1, 2))
    invalid = ~np.stack(ok).all(0)
    bad = invalid | alarm | veto | (outside > 0)
    guard = dict(invalid=invalid, alarm=alarm, excluded=veto, outside=outside, failed=bad,
                 paths=np.add(*reference), erased=np.add(*gone), max_error=np.maximum(*position))
    frames = np.stack(exact, 2)
    equal = (frames[::2] == frames[1::2]).all((1, 2))
    addr = out['address'][:, k]
    assert np.isin(addr, range(4)).all()
    status = (m == 1) & (raw['flip'][i] == addr+1)
    for t in (addr, status, reply, mask):
        same(t[::2][equal], t[1::2][equal])

    def errors(answer):
        err = answer != y[:, None, None]
        right = np.where(status[:, None], err[:, :, 1], err[:, :, 0])
        wrong = np.where(status[:, None], err[:, :, 0], err[:, :, 1])
        return 19*right+wrong, right, wrong

    loss, right, wrong = errors(reply)
    native = np.where(old[:, None, None] == 3, unmasked[:, :3], old[:, None, None] == 2)
    records = dict(loss=loss, accurate=right, inaccurate=wrong, fallback=~native_ok,
                   fallback20=loss*(~native_ok[:, None]),
                   original20=errors(native)[0]*native_ok[:, None],
                   original_changed=((reply[:, :3] != native).any(2) & native_ok[:, None]),
                   empty=old == 0, unavailable=old == 4,
                   fused_excluded=(old & (1 << y)) == 0,
                   forced_false=native_ok & ((old & (1 << y)) == 0),
                   protected_excluded=veto, dual=mask == 3, failed=bad,
                   query_true=status, left=caught[0], right=caught[1], hits=caught[0] & caught[1])
    return y, records, guard, equal, frames[:, 0]


def selected(raw, out, case):
    n = np.prod(SHAPE)
    choices = out['choice']
    assert choices.shape == (n, 6) and np.isin(choices, [0, 1]).all()
    assert not choices[:, 0].any() and choices[:, 1].all()
    planes = symbols(raw)
    a, b = (screen(raw, out, case, k, planes) for k in range(2))
    same(a[0], b[0])
    same(a[4], b[4])
    same_first = (a[4][::2] == a[4][1::2]).all(1)
    same(choices[::2][same_first], choices[1::2][same_first])
    equal = np.column_stack([a[3], b[3]])
    collide = ((choices[::2] == choices[1::2]) &
               np.take_along_axis(equal, choices[::2], 1))
    data = {}
    for key in a[1]:
        pair = np.stack([a[1][key], b[1][key]], 1)
        data[key] = pair[np.arange(n)[:, None], choices]
    data['late'] = choices
    data['twins'] = np.zeros_like(choices)
    data['twins'][::2] = collide
    assert ((data['loss'][::2]+data['loss'][1::2])[collide] == 20).all()
    guard = {key:np.stack([a[2][key], b[2][key]], 1) for key in a[2]}
    return {k:group_sum(v, case) for k, v in data.items()}, guard


def collect(lock):
    group = bank(lock)
    complete, audit = [], []
    case = np.indices(SHAPE).reshape(7, -1)
    i = case[0]
    for j in range(10):
        sl = slice(j*40, j*40+40)
        subtotal = {}
        failed = np.zeros(40, bool)
        for law in LAWS:
            raw, out = (load(f) for f in paths(law, j))
            for k, v in group.items():
                same(raw[k], v[sl])
            block, guard = selected(raw, out, case)
            for key, value in block.items():
                subtotal[key] = subtotal.get(key, 0)+value
            failed |= guard['failed'].reshape(40, -1).any(1)
            for released in [False, True]:
                take = group['keep'][sl][i] if released else np.ones(len(i), bool)
                t = {k:int(v[take].sum()) for k, v in guard.items() if k != 'max_error'}
                audit.append(dict(shard=j, law=law, subset='released' if released else 'all',
                                  packets=int(take.sum())*2, **t, max_error=float(guard['max_error'][take].max())))
        total = dict(failure=failed, **subtotal)
        complete.append(total)
        print('DUAL_SCORE', j, flush=True)
    records = {k:np.concatenate([v[k] for v in complete]) for k in complete[0]}
    data = dict(**group, **records)
    same(data['loss'], 19*data['accurate']+data['inaccurate'])
    # Equal per-camera fault marginals conditional on the fixed slate.
    for k in ('left', 'right'):
        same(data[k][:, :, 0, :2]*3, data[k][:, :, 1, :2])
        assert (data[k][:, :, 0, :2] == 96).all()
    return data, audit


def report(group):
    results = []
    for a, p, c in product(range(2), range(2), range(len(CLOCKS))):
        index = group['keep'], a, p, c
        t = {k:v[index].sum(0) for k, v in group.items() if v.ndim >= 4}
        n = 360*128*(1+2*p)
        twins = int(t['twins'])
        scalar = {k:int(t[k]) for k in ('late', 'left', 'right', 'hits', 'query_true',
                  'dual', 'failed', 'fallback', 'empty', 'unavailable', 'fused_excluded',
                  'forced_false', 'protected_excluded')}
        assert scalar['empty']+scalar['unavailable'] == scalar['fallback']
        assert scalar['fused_excluded'] == scalar['forced_false']+scalar['fallback']
        for r, who in enumerate(READERS):
            loss = int(t['loss'][r])
            assert 20*twins <= loss <= 20*n
            results.append(dict(arm='RM'[a], panel='SA'[p], clock=CLOCKS[c], reader=who,
                pairs=n//2, twins=twins, twin_pct=200*twins/n, n=n, expected20=loss,
                error_pct=5*loss/n, residual20=loss-20*twins,
                accurate=int(t['accurate'][r]), inaccurate=int(t['inaccurate'][r]),
                fallback20=int(t['fallback20'][r]),
                original20=int(t['original20'][r]) if r < 3 else '',
                original_changed=int(t['original_changed'][r]) if r < 3 else '', **scalar))
    return results


def score(lock):
    data, checks = collect(lock)
    dst = HERE/'groups.npz'
    if not dst.exists():
        save(dst, **data)
    saved = load(dst)
    assert set(saved) == set(data)
    for k, v in data.items():
        same(saved[k], v)
    table('safety.csv', checks)
    table('results.csv', report(data))
    table('contrasts.csv', comparisons(data))
    summary = dict(lock=lock, clocks=CLOCKS, readers=READERS,
                   axes=['group', 'arm RM', 'panel SA', 'clock', 'reader if applicable'])
    for name in ['all', 'released']:
        keep = data['keep'] if name == 'released' else np.ones(400, bool)
        n = int(keep.sum())
        total = int(data['failure'][keep].sum())
        rows = [v for v in checks if v['subset'] == name]
        fields = {k:sum(v[k] for v in rows) for k in ('packets', 'invalid', 'alarm',
                  'excluded', 'outside', 'failed', 'paths', 'erased')}
        assert fields['packets'] == n*2048
        assert (fields['failed'] > 0) == (total > 0)
        summary[name] = dict(groups=n, failing_groups=total,
                             upper95_if_zero=None if total else 1-.05**(1/n),
                             max_error=max(v['max_error'] for v in rows), **fields)
    dump(HERE/'summary.json', summary)
    print(json.dumps(summary['released']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    score(ap.parse_args().lock)
