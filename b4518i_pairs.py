"""Describe an information constraint in the fixed B45.18 world pairs.

Post-design, with no new estimates, model fits or significance tests. Read
lossless stereo bytes and frozen decisions, without calling any renderer,
motion estimator, decoder, clock, camera packet builder or scoring program.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent/'b45'/'timing'
BASE = ('014', '034', 'C', 'Phase', 'Memory', 'Rule')
BOOK = (
    ('test', 'A', 24, '8728121d60347b35dc3452ca988f81dcf0a674ca6f25991684d7b26be5476931'),
    ('probe', 'NS', 10, 'ba3002d1c9870d592cc0c70800288029cc7d27915f1332547f67e2a74a9fc7f3'),
    ('repair', 'NQ', 10, 'c89e1f929ea8dfda40455723fae21cc53d3f874091eb23b32bde1da608685fae'))


def check(file, expected):
    assert sha256(file.read_bytes()).hexdigest() == expected, file


def stereo(raw):
    """Unambiguous sparse bytes, including each camera's count and pixel addresses."""
    counts, value = raw['counts'], raw['pixels']
    at = raw['index'].astype('i4')
    assert counts.shape[1:] == (2,) and counts.min() >= 0
    assert counts.sum() == len(at) == len(value)
    assert at.min() >= 0 and at.max() < 19200 and value.dtype == np.uint8
    assert (value > 0).all()
    start = np.r_[0, counts.ravel().cumsum(dtype='i8')]
    row = np.repeat(np.arange(counts.size), counts.ravel().astype('i8'))
    assert (np.diff(19200*row+at) > 0).all()
    assert raw['link'].min() >= 0 and raw['link'].max() < len(counts)
    return [(int(counts[k, 0]), at[left:right].tobytes(), value[left:right].tobytes())
            for k, (left, right) in enumerate(zip(start[:-1:2], start[2::2], strict=True))]


def shard(trial, panel, name, j, ledger):
    stem = f'{name}_{j:02d}'+('' if trial == 'test' else '_'+panel)
    raw, out = [ROOT/trial/(stem+'_'+tag+'.npz') for tag in ['raw', 'out']]
    for f in [raw, out]:
        check(f, ledger['b45/timing/'+trial+'/'+f.name])
    with np.load(raw, allow_pickle=False) as f:
        data = {k:f[k] for k in ('seed', 'hom', 'keep', 'flip', 'width', 'polarity',
                                  'white', 'entry', 'link', 'counts', 'index', 'pixels')}
    with np.load(out, allow_pickle=False) as f:
        if trial == 'test':
            # Main decision file stores the static schedule index, 2 for 014 and 5 for 034.
            column = f['clock'][..., [6, 5, 1, 3]]
            assert np.isin(column, [2, 5]).all()
            decision = np.concatenate([np.zeros_like(column[..., :1]), np.ones_like(column[..., :1]),
                                       (column == 5).astype('u1')], axis=-1)
        elif trial == 'probe':
            decision = f['choice']
        else:
            decision = np.concatenate((f['choice'], f['extra']), axis=-1)
    assert np.isin(decision, [0, 1]).all() and data['keep'].sum() == 36
    return data, stereo(data), decision


def critical(source, key, event):
    """Inspect both full timelines. At a critical moment only one can resolve the pair."""
    data, photos, clocks = source
    i, rig, mode = key
    worlds = clocks[i, rig, mode, event]
    assert np.array_equal(worlds[0], worlds[1])
    target = event % 4 == 3
    kind = 2+event//4
    link = data['link'][i, rig]
    for late, slots in enumerate(((0, 1, 4, 5), (0, 3, 4, 5))):
        for position, step in enumerate((0, 1, 3, 4)):
            both = []
            for world in (0, 1):
                frames = []
                for j, tick in enumerate(slots):
                    flip = int(bool(mode) and data['flip'][i] == j+1)
                    src = kind if tick == step else world
                    frames.append(photos[link[flip, src, tick]])
                both.append(frames)
            pivotal = position == event % 4
            if pivotal:
                assert both[0][0] == both[1][0]
                if late:
                    assert first == both[0][0]
                else:
                    first = both[0][0]
            assert (both[0] == both[1]) == (pivotal and late != target)
    return first, worlds[0]


def panel_rows(trial, panel, blocks, folder, ledger):
    clocks = BASE+(('U', 'V') if trial == 'repair' else ())
    totals = {(a, c):Counter() for a in 'RM' for c in clocks}
    for extra, j in product(['', 'T'], range(blocks)):
        left, right = [shard(trial, panel, name+extra, j, ledger) for name in 'FD']
        f, d = left[0], right[0]
        for k in ('seed', 'hom', 'keep', 'flip', 'width', 'polarity', 'white'):
            assert np.array_equal(f[k], d[k]), (trial, panel, extra, j, k)
        for key in product(np.flatnonzero(f['keep']), range(2), range(2)):
            i, rig, mode = key
            fifth = np.array_equal(f['entry'][i, rig], d['entry'][i, rig])
            for offset, arm in [(0, 'R'), (4, 'M')]:
                a, x = critical(left, key, offset)
                b, y = critical(right, key, offset+3)
                sixth = a == b
                for name, first, second in zip(clocks, x, y, strict=True):
                    u, v = int(first), int(second)
                    if fifth and sixth:
                        assert u == v
                    totals[arm, name].update(n=1, same5=int(fifth), same6=int(sixth),
                        same_all=int(fifth and sixth), both_right=(1-u)*v, both_wrong=u*(1-v),
                        early_early=(1-u)*(1-v), late_late=u*v, missed=u+1-v,
                        right_when_shared=int(sixth)*(1-u)*v, wrong_when_shared=int(sixth)*u*(1-v))
    with (folder/'results.csv').open(encoding='utf8', newline='') as f:
        lookup = {(r['arm'], r['clock']):r for r in csv.DictReader(f) if
                  r.get('panel', 'A') == panel and r['reader'] == 'H'}
    for (arm, name), stats in totals.items():
        n = stats['n']
        assert n == blocks*36*8 == int(lookup[arm, name]['pairs'])//8
        assert n == sum(stats[k] for k in ('both_right', 'both_wrong', 'early_early', 'late_late'))
        assert int(lookup[arm, name]['twins']) == stats['missed'] == n-stats['both_right']+stats['both_wrong']
        yield dict(trial=trial, panel=panel, arm=arm, clock=name, **stats)


def main(write):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    records = []
    for trial, panels, blocks, digest in BOOK:
        folder = ROOT if trial == 'test' else ROOT/trial
        check(folder/'bound.json', digest)
        meta = json.loads((folder/'summary.json').read_bytes())
        check(folder/'results.csv', meta['sha256']['results.csv'])
        ledger = json.loads((folder/'bound.json').read_bytes())
        for panel in panels:
            records.extend(panel_rows(trial, panel, blocks, folder, ledger))
            print('PAIRED_INPUTS', trial, panel, flush=True)
    body = io.StringIO()
    table = csv.DictWriter(body, fieldnames=records[0].keys(), lineterminator='\n')
    table.writeheader()
    table.writerows(records)
    file = ROOT/'repair'/'paired_inputs.csv'
    blob = body.getvalue().encode('utf-8')
    if write and not file.exists():
        with file.open('xb') as f:
            f.write(blob)
    assert file.read_bytes() == blob
    print('PAIR_ACCOUNTING', len(records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Create the missing diagnostic table')
    main(parser.parse_args().write)
