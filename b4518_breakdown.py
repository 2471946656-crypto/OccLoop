"""Descriptive B45.18 accounting. No refitting, threshold selection or new tests of superiority.

Read only the public grouped records and the probe's already fixed action choices.
Attribution is a matched 2x2 replacement of the clock and readout, in both orders.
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


HERE = Path(__file__).resolve().parent/'b45'/'timing'
PROBE = HERE/'probe'
ACTIONS = ['014', '034', 'C', 'Phase', 'Memory', 'Rule']
DECODERS = ['G', 'B', 'P', 'K', 'H', 'T']


def doc(file):
    return json.loads(file.read_bytes())


def rows(file):
    with file.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def verify(file, key):
    assert sha256(file.read_bytes()).hexdigest() == key, file


def table(file, records, write):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(records[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    contents = text.getvalue().encode('utf8')
    if write and not file.exists():
        with file.open('xb') as f:
            f.write(contents)
    assert contents == file.read_bytes(), file


def collect(folder, groups):
    summary = doc(folder/'summary.json')
    assert summary['passed'] and summary['failed_groups'] == 0
    for f, digest in summary['sha256'].items():
        verify(folder/f, digest)
    with np.load(folder/'groups.npz', allow_pickle=False) as data:
        record = dict(data)
    keep = record['keep']
    assert keep.shape == (groups,) and (keep.reshape(-1, 20).sum(1) == 18).all()
    assert len(set(record['seed'])) == groups
    if folder == PROBE:
        assert not record['failure'].any()
        assert abs((1-summary['upper95'])**360-.05) < 1.e-12
        assert summary['upper95'] < .01
    else:
        assert not record['safety'].any()
    return record


def match_totals(probe):
    """Check every printed stress cell, safety denominator and block marginal."""
    laws = ['F', 'D', 'FT', 'DT']
    grid = set(product('RM', 'NS', laws, range(10)))
    guards = set(product(grid, ['all', 'release']))
    for row in rows(PROBE/'guard.csv'):
        key = row['arm'], row['panel'], row['law'], int(row['block'])
        guards.remove((key, row['population']))
        size = 40 if row['population'] == 'all' else 36
        assert int(row['n']) == size*2*2*4*2*2
        for field in ('invalid', 'empty', 'excluded', 'erased', 'outside', 'failed'):
            assert int(row[field]) == 0
        assert float(row['max_error']) <= .02
    assert not guards
    strata = set(product(grid, ACTIONS))
    checks = Counter()
    for row in rows(PROBE/'strata.csv'):
        a, b, law, block, tick = (row[k] for k in ('arm', 'panel', 'law', 'block', 'clock'))
        j = int(block)
        strata.remove(((a, b, law, j), tick))
        assert int(row['pairs']) == 36*16
        for k in ['twins', 'late', *(d+'20' for d in DECODERS)]:
            checks[a, b, j, tick, k] += int(row[k])
    assert not strata
    keep = probe['keep']
    cells = set(product('RM', 'NS', ACTIONS, DECODERS))
    for row in rows(PROBE/'results.csv'):
        a, b, tick, tag = (row[k] for k in ('arm', 'panel', 'clock', 'reader'))
        cells.remove((a, b, tick, tag))
        col, read = ACTIONS.index(tick), DECODERS.index(tag)
        ix = ('RM'.index(a), 'NS'.index(b), keep, col)
        loss = probe['loss'][ix+(read,)]
        twins = probe['twins'][ix]
        assert (loss >= 20*twins).all()
        assert int(row['expected20']) == int(loss.sum()) == 19*int(row['accurate'])+int(row['inaccurate'])
        assert int(row['residual20']) == int(loss.sum()-20*twins.sum())
        assert int(row['pairs']) == 360*64 and int(row['n']) == 360*128
        assert abs(float(row['error_pct'])-5*int(loss.sum())/(360*128)) < 1.e-12
        assert abs(float(row['twin_pct'])-100*int(twins.sum())/(360*64)) < 1.e-12
        for f, code in [('accurate', 'correct'), ('inaccurate', 'flipped')]:
            assert int(row[f]) == int(probe[code][ix+(read,)].sum())
        for f, code in [('twins', 'twins'), ('late', 'late'), ('query_true', 'status'),
                        ('template_tie', 'tie'), ('dual', 'dual')]:
            assert int(row[f]) == int(probe[code][ix].sum())
        for k, value in [('twins', twins), ('late', probe['late'][ix]), (tag+'20', loss)]:
            for j, n in enumerate(value.reshape(10, 36).sum(axis=1)):
                assert int(n) == checks[a, b, j, tick, k]
    assert not cells


def allocate(main, probe):
    columns = doc(HERE/'develop.json')['data']['R']
    clocks, readers = columns['clocks'], columns['readers']
    plans = doc(HERE/'develop.json')['best']
    output = []
    for a, arm in enumerate('RM'):
        assert plans[arm]['G'] == plans[arm]['B'] == 'Phase'
        for panel in ('main', 'N', 'S'):
            if panel == 'main':
                data, loc, names, methods = main, (a, main['keep']), clocks, readers
            else:
                data, loc = probe, (a, 'NS'.index(panel), probe['keep'])
                names, methods = ACTIONS, DECODERS
            g = int(data['keep'].sum())
            scale = g*128*20

            def loss(clock, reader):
                return data['loss'][loc+(names.index(clock), methods.index(reader))].astype('i8')

            def bound(clock):
                return 20*data['twins'][loc+(names.index(clock),)].astype('i8')

            for tick, old in product(['014', '034', 'Phase', 'Memory', 'Rule'], 'GB'):
                # The four cells are matched by group, not by success or by the selected clock.
                u, v = loss(tick, old), loss('C', old)
                w, z = loss(tick, 'H'), loss('C', 'H')
                l, r = bound(tick), bound('C')
                assert all((d >= floor).all() for d, floor in [(u, l), (v, r), (w, l), (z, r)])
                cells = dict(joint=u-z, timing_old=u-v, reader_C=v-z, reader_ref=u-w,
                             timing_H=w-z, floor=l-r, remaining_H=(w-l)-(z-r))
                assert (cells['joint'] == cells['timing_old']+cells['reader_C']).all()
                assert (cells['joint'] == cells['reader_ref']+cells['timing_H']).all()
                assert (cells['timing_H'] == cells['floor']+cells['remaining_H']).all()
                output.append(dict(arm=arm, panel=panel, reference=tick, old=old, groups=g, n=128*g,
                                   **{k+'20':int(d.sum()) for k, d in cells.items()},
                                   **{k+'_pp':format(100*int(d.sum())/scale, '.9f') for k, d in cells.items()}))
    return output


def switches(probe):
    """The common sixth exposure is identical in the pair at both pivotal events."""
    manifest = doc(PROBE/'bound.json')
    verify(PROBE/'design.npz', manifest['b45/timing/probe/design.npz'])
    with np.load(PROBE/'design.npz', allow_pickle=False) as f:
        keep, amplitude = f['keep'], f['amplitude']
        assert np.array_equal(f['seed'], probe['seed']) and np.array_equal(keep, probe['keep'])
    counts = np.zeros((2, 2, 400, 6, 4), dtype='i8')
    predicted = np.zeros_like(probe['twins'], dtype='i8')
    for law, j in product(('F', 'D', 'FT', 'DT'), range(10)):
        s = slice(40*j, 40*j+40)
        event = int(law.startswith('D'))
        choices = []
        for panel in 'NS':
            path = PROBE/f'{law}_{j:02d}_{panel}_out.npz'
            verify(path, manifest['b45/timing/probe/'+path.name])
            with np.load(path, allow_pickle=False) as f:
                pick = f['choice']
            assert pick.shape == (40, 2, 2, 8, 2, 6) and np.isin(pick, [0, 1]).all()
            assert not pick[..., 0].any() and pick[..., 1].all()
            choices.append(pick)
        for a in range(2):
            # If F loses .375, 014 must cover .75. If D loses 1.625, 034 must cover 1.25.
            pivotal = 4*a+3*event
            flags = []
            for b, choice in enumerate(choices):
                both = choice[:, :, :, pivotal]
                assert np.array_equal(both[..., 0, :], both[..., 1, :])
                failed = both[..., 0, :] != event
                predicted[a, b, s] += failed.sum((1, 2))
                flags.append(failed)
            code = 2*flags[0]+flags[1]
            for k in range(4):
                counts[a, event, s, :, k] += (code == k).sum((1, 2))
    assert np.array_equal(predicted, probe['twins'])
    output = []
    for a, event, sign, col in product(range(2), range(2), (-1, 1), range(6)):
        sel = keep & (amplitude == sign*.1)
        stable, lost, saved, missed = map(int, counts[a, event, sel, col].sum(0))
        n = int(sel.sum())
        assert stable+lost+saved+missed == n*8
        if col in (0, 1, 4) or (a == 0 and event == 0):
            assert lost+saved == 0
        output.append(dict(arm='RM'[a], branch='FD'[event], sign=sign, clock=ACTIONS[col],
                           groups=n, opportunities=n*8, retained=stable, lost=lost, saved=saved,
                           missed_both=missed, wrong_N=missed+saved, wrong_S=missed+lost))
    return output


def main(write=False):
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    primary = collect(HERE, 960)
    probe = collect(PROBE, 400)
    assert not set(primary['seed']) & set(probe['seed'])
    match_totals(probe)
    first = allocate(primary, probe)
    second = switches(probe)
    table(HERE/'breakdown.csv', first, write)
    table(PROBE/'switches.csv', second, write)
    print('B4518_ACCOUNTED', len(first), 'decompositions and', len(second), 'pivotal rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Create only missing descriptive tables')
    main(parser.parse_args().write)
