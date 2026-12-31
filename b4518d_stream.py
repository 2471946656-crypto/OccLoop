"""Test the standalone B45.18b receiver on paid observations only."""
import argparse
from collections import Counter
from itertools import product
import numpy as np
from b4518_core import ROOT, TIMES, digest, dump, load, save, same
from b4518d_score import bank
from b4518d_eyes import MENU, SHAPE
from b45.timing.dual.observer import Observer

HERE = ROOT/'dual'


def ticket(raw, out, i, rig, mode, arm, left, right, w):
    row = np.ravel_multi_index((i, rig, mode, arm, left, right, w), SHAPE)
    clock = int(out['choice'][row, 2])
    slots = MENU[clock]
    arr = np.zeros((9, 2, 19200), 'u1')
    arr[:4] = raw['white'][i].reshape(4, 2, -1)
    arr[4] = raw.get('stop', raw['entry'])[i, rig].reshape(2, -1)
    ends = np.r_[0, raw['counts'].ravel().cumsum(dtype='i8')]
    for ordinal, tick in enumerate(slots[5:]):
        flip = int(mode and raw['flip'][i] == ordinal+1)
        for eye, affected in enumerate((left, right)):
            which = 2+arm if tick == [5, 6, 8, 9][affected] else w
            plane = 2*raw['link'][i, rig, flip, which, tick-5]+eye
            read = slice(ends[plane], ends[plane+1])
            arr[5+ordinal, eye, raw['index'][read]] = raw['pixels'][read]
    request = dict(gray=arr.reshape(9, 2, 120, 160), times=TIMES[slots],
                   width=raw['width'][i, slots], polarity=raw['polarity'][i, slots],
                   hom=raw['hom'][i])
    return request, row, clock


def run(sample, out, row, k, stats):
    observer = Observer(sample['hom'])
    count = observer.state_bytes
    for j, pair in enumerate(zip(sample['gray'], sample['width'], sample['polarity'],
                                  sample['times'], strict=True)):
        assert observer.expected_seconds == pair[-1]
        result = observer.push(*pair)
        assert count == observer.state_bytes
        if j == 5:
            assert result['clock'] == ['014', '034'][k]
            same(result['remaining_seconds'], sample['times'][6:])
        elif j != 8:
            assert result is None
    assert observer.expected_seconds is None
    assert result.seconds == sample['times'][5+out['address'][row, k]]
    assert result.alarm == out['alarm'][row, k]
    assert sum(1 << b for b in result.candidates) == out['mask'][row, k]
    for bit in (0, 1):
        got = result.resolve(bit)['forced']
        for index, tag in enumerate(['H', 'K', 'J'], 2):
            assert got[tag] == out['policies'][row, k, index, bit]
            stats['conditional_picks'] += 1
    stats['buffer_bytes'] = int(count)
    stats['takes'] += 1
    stats['late'] += k
    stats['alarms'] += int(result.alarm)


def demos(raw, out):
    # First released D, M case with an early seventh pair. Keep the left
    # fault at 1.625 and change the right from 1.625 to .75. No ranking used.
    for i in np.flatnonzero(raw['keep']):
        sources = [ticket(raw, out, i, 0, 0, 1, 3, right, w)
                   for right, w in product((3, 1), (0, 1))]
        if any(k for _, _, k in sources):
            continue
        a, b, c, d = [v[0] for v in sources]
        for key in a:
            same(a[key], b[key])
            if key != 'gray':
                same(a[key], c[key])
                same(c[key], d[key])
        same(a['gray'][:6], c['gray'][:6])
        same(a['gray'][:, 0], c['gray'][:, 0])
        same(c['gray'][:, 0], d['gray'][:, 0])
        assert not np.array_equal(c['gray'], d['gray'])
        result = {}
        for name, (packet, row, k) in zip(['sync', 'split0', 'split1'],
                                          [sources[0], sources[2], sources[3]], strict=True):
            run(packet, out, row, k, Counter())
            dest = HERE/(name+'.npz')
            if not dest.exists():
                save(dest, **packet)
            for key, value in load(dest).items():
                same(packet[key], value)
            result[name] = dict(file=dest.name, sha256=digest(dest), row=int(row),
                                right_changed_vs_S=np.flatnonzero(
                                    (packet['gray'][:, 1] != a['gray'][:, 1]).any((1, 2))).tolist(),
                                forced=out['policies'][row, k, 2:5, 0].tolist())
        return dict(seed=int(raw['seed'][i]), law='D', arm='M', rig=0, mode=0,
                    extra_identical_sync_row=int(sources[1][1]), examples=result)
    return None


def main(lock):
    group = bank(lock)
    stats = Counter()
    found = None
    laws = ['F', 'D', 'FT', 'DT']
    for j, law in product(range(10), laws):
        raw, out = (load(HERE/f'{law}_{j:02d}_{tag}.npz') for tag in ['raw', 'out'])
        if not found and law == 'D':
            found = demos(raw, out)
        for i, seed in enumerate(group['seed'][40*j:40*j+40]):
            assert seed == raw['seed'][i]
            rng = np.random.default_rng([451820, seed])
            idx, rig, mode, arm, left, diff = [int(rng.integers(n)) for n in [4, 2, 2, 2, 4, 3]]
            if law != laws[idx]:
                continue
            for right, world in product([left, (left+1+diff) % 4], [0, 1]):
                sample, row, branch = ticket(raw, out, i, rig, mode, arm, left, right, world)
                run(sample, out, row, branch, stats)
        if law == 'DT':
            print('DUAL_STREAM', j, stats['takes'], flush=True)
    assert found is not None
    assert stats['takes'] == 1600 and stats['conditional_picks'] == 9600
    dump(HERE/'stream.json', dict(lock=lock, totals=dict(stats), example=found))
    print('DUAL_RECEIVER', dict(stats))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
