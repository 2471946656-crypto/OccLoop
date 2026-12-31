"""Camera-only development replay, using one sequence from each of 240 groups.

Export exactly the fitted C, H and Fisher head. Never fit or read test identities.
Timing starts when an integrated pair is already in memory. No I/O or camera delays.
"""
import argparse
import csv
import io
import json
import importlib.util
import os
import platform
from time import perf_counter_ns
import numpy as np
from b4518_core import (ROOT, REFERENCE, SIZE, LAWS, TIMES, SLOTS, STATIC,
                        same, require, digest, dump, save, scene, load, path)

ONLINE = '007eb5903ccec4745dcbaa8ac6f26c1f9ef6911d848c6dffe1805e8f2dc78604'


def export():
    require('train')
    model = json.loads((ROOT/'model.json').read_bytes())
    calibration = json.loads((REFERENCE/'calibration.json').read_bytes())['fitted']['memory']
    assert digest(REFERENCE/'online.py') == ONLINE
    dump(ROOT/'network.json', dict(protocol='B45.18', source=digest(ROOT/'model.json'),
         C=model['timing']['C'], fisher=calibration['fisher48'],
         H={k:model['reader'][k] for k in ('mlp', 'mean', 'scale')}))


def program():
    spec = importlib.util.spec_from_file_location('stream', ROOT/'stream.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def camera(raw, q, rig, mode, event, world, k):
    """Build one file containing only the selected exposures, no privileged fields."""
    slots = SLOTS[k]
    positions = np.r_[0, raw['counts'].ravel().cumsum(dtype='i8')]
    gray = np.zeros((9, 2, 120, 160), 'u1')
    gray[:4] = raw['white'][q]
    gray[4] = raw['entry'][q, rig]
    for j, t in enumerate(slots[5:], start=1):
        reverse = int(mode == 1 and raw['flip'][q] == j)
        source = world
        if event == 8:
            source = world+4
        elif t == (5, 6, 8, 9)[event % 4]:
            source = 2+int(event >= 4)
        pair = raw['link'][q, rig, reverse, source, t-5]
        for cam in (0, 1):
            index = int(2*pair+cam)
            a, b = positions[index:index+2]
            gray[j+4, cam].flat[raw['index'][a:b]] = raw['pixels'][a:b]
    return dict(gray=gray, hom=raw['hom'][q], width=raw['width'][q, slots],
                polarity=raw['polarity'][q, slots], times=TIMES[slots])


def replay(program, packet):
    s = program.Stream(packet['hom'])
    times = []
    for j, row in enumerate(zip(packet['gray'], packet['width'], packet['polarity'],
                                packet['times'], strict=True)):
        assert s.expected_seconds == row[-1]
        start = perf_counter_ns()
        result = s.push(*row)
        times.append(perf_counter_ns()-start)
        if j == 5:
            choice = result['clock']
            same(result['remaining_seconds'], packet['times'][6:])
        elif j != 8:
            assert result is None
    assert s.expected_seconds is None and len(times) == 9
    return choice, result, times, s.state_bytes


def cases():
    for j in range(6):
        for index, law in enumerate(LAWS):
            raw = scene('dev', law, j)
            pred = load(path('dev', law, j, 'out'))
            for q in range(index, SIZE, 4):
                i = j*SIZE+q
                key = (q, i//4 % 2, i//8 % 2, i % 9, i//16 % 2)
                k = int(pred['clock'][key][-1])
                yield i, law, k, key, camera(raw, *key, k), pred


def timing(write):
    export()
    m = program()
    rows, found, misses = [], set(), []
    for i, law, k, key, sample, out in cases():
        if not rows:
            for _ in range(4):
                replay(m, sample)
        choice, req, delta, state_bytes = replay(m, sample)
        assert choice == STATIC[k]
        address = out['address'][key][k]
        assert req.seconds == TIMES[SLOTS[k, 5+address]]
        assert sum(1 << a for a in req.candidates) == out['mask'][key][k]
        for bit in (0, 1):
            answer = req.resolve(bit)
            same([answer['forced_G'], answer['forced_H']], out['policies'][key][k, [0, 4], bit])
        window = np.diff(sample['times'])-(sample['width'][:-1]+sample['width'][1:])/2
        misses.append((np.array(delta[:-1]) > window*1.e9).astype(int))
        if choice not in found:
            name = ROOT/('example_'+choice+'.npz')
            if write and not name.exists():
                save(name, **sample)
            if name.exists():
                with np.load(name) as f:
                    assert set(f) == set(sample)
                    for tag, v in sample.items():
                        same(v, f[tag])
            found.add(choice)
        rows.append(dict(group=i, law=law, rig=key[1], mode=key[2], event=key[3], world=key[4],
                         clock=choice, **{f't{a}_ns':val for a, val in enumerate(delta)}))
    rows.sort(key=lambda x:x['group'])
    assert [r['group'] for r in rows] == list(range(240)) and found == {'014', '034'}
    values = np.array([[v[f't{i}_ns'] for i in range(9)] for v in rows])
    def describe(x):
        a = np.sort(x)
        return dict(median_ms=float(np.median(a))*1.e-6, p95_ms=float(a[227])*1.e-6,
                    max_ms=float(a[-1])*1.e-6)
    timing = dict(entry=describe(values[:, 4]), choice=describe(values[:, 5]),
                  final=describe(values[:, 8]), total=describe(values.sum(1)))
    summary = dict(source='development', python=platform.python_version(), numpy=np.__version__,
                   system=platform.system(), omp=os.getenv('OMP_NUM_THREADS'),
                   openblas=os.getenv('OPENBLAS_NUM_THREADS'), groups=len(rows), clocks={
                       c:sum(r['clock'] == c for r in rows) for c in sorted(found)},
                   decisions=len(rows)*4, timings=timing, state_bytes=state_bytes,
                   late_by_stage=np.sum(misses, axis=0).tolist(),
                   over_shortest_gap=int((values[:, 5] > 354000000).sum()), gap_ms=354,
                   source_sha256={f:digest(ROOT/f) for f in ['stream.py', 'network.json',
                                       'example_014.npz', 'example_034.npz'] if (ROOT/f).exists()})
    if write:
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        with (ROOT/'runtime.csv').open('xb') as f:
            f.write(stream.getvalue().encode())
        summary['runtime_sha256'] = digest(ROOT/'runtime.csv')
        dump(ROOT/'runtime.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--record', action='store_true', help='First local recording only')
    args = ap.parse_args()
    timing(args.record)
