"""Direct numeric checks of the published B45.18 tables using the grouped arrays only."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent/'b45'/'timing'


def doc(name):
    return json.loads((HERE/name).read_bytes())


def rows(name):
    with (HERE/name).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def fingerprint(x):
    return sha256(np.array(x, dtype='<i4').tobytes()).hexdigest()


def test(delta, row, denominator):
    v = np.array(delta, 'i8')
    assert len(v) == 864 and int(row['denominator']) == denominator
    assert fingerprint(v) == row['delta_sha256']
    a, b = int((v > 0).sum()), int((v < 0).sum())
    assert [a, b, 864-a-b] == [int(row[k]) for k in ('wins', 'losses', 'ties')]
    m = a+b
    coeff = count = 1
    for i in range(1, min(a, b)+1):
        coeff = coeff*(m-i+1)//i
        count += coeff
    p = min(1., count*2/(1 << m))
    assert float(row['p']) == p
    source = np.random.PCG64([451804, int(row['index'])])
    # Consume raw bytes in a different batch size and use independent order statistics.
    batch = []
    for _ in range(200):
        draw = source.random_raw(86400)
        ok = draw[draw >= (1 << 64) % 864]
        while len(ok) < 86400:
            more = source.random_raw(86400-len(ok))
            ok = np.r_[ok, more[more >= (1 << 64) % 864]]
        ix = np.remainder(ok, 864).reshape(100, 864)
        batch.extend(np.add.reduce(v[ix], axis=1).tolist())
    score = sorted(batch)
    assert fingerprint(score) == row['bootstrap_sha256']
    total, low, high = int(sum(map(int, v))), score[499], score[19499]
    expected = 'unresolved'
    if p < .05/68:
        if min(a-b, total, low) > 0:
            expected = 'better'
        if max(a-b, total, high) < 0:
            expected = 'worse'
    assert expected == row['verdict']
    for value, key, unit in [(total, 'net', 'gain_pp'), (low, 'lower', 'lower_pp'),
                             (high, 'upper', 'upper_pp')]:
        assert value == int(row[key])
        assert isclose(float(row[unit]), 100*value/denominator, abs_tol=1.e-12)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    summary = doc('summary.json')
    for name, h in summary['sha256'].items():
        assert sha256((HERE/name).read_bytes()).hexdigest() == h
    with np.load(HERE/'groups.npz') as f:
        data = dict(f)
    selected = data['keep']
    assert len(selected) == 960 and selected.sum() == 864
    assert not data['safety'].any()
    assert summary['failed_groups'] == 0 and summary['passed']
    assert abs((1-summary['group_upper95'])**864-.05) < 1.e-12
    refs = doc('develop.json')
    names = refs['data']['R']['clocks']
    decoders = refs['data']['R']['readers']
    for arm in 'RM':
        values = refs['data'][arm]['error20']
        for k, reader in enumerate(decoders):
            choice = min(range(16), key=lambda a:values[a][k])
            assert refs['best'][arm][reader] == names[choice]
    detail = defaultdict(lambda:defaultdict(int))
    for record in rows('conditions.csv'):
        key = tuple(record[k] for k in ('arm', 'clock', 'reader'))
        assert int(record['expected20']) == 19*int(record['accurate'])+int(record['inaccurate'])
        for k in ['twins', 'n', 'expected20', 'query_true', 'dual', 'early',
                  'accurate', 'inaccurate', 'diverged']:
            detail[key][k] += int(record[k])
    assert len(detail) == 270
    theoretical = {}
    for row in rows('results.csv'):
        tag = tuple(row[k] for k in ('arm', 'clock', 'reader'))
        arm, clock, reader = tag
        index = 'RMO'.index(arm)
        column = names.index(clock)
        for k, z in detail.pop(tag).items():
            assert z == int(row[k])
        loss = data['loss'][index, selected, column, decoders.index(reader)]
        twins = data['twins'][index, selected, column]
        assert (loss >= 20*twins).all()
        assert loss.sum() == int(row['expected20']) and twins.sum() == int(row['twins'])
        assert int(row['residual20']) == int(loss.sum()-20*twins.sum())
        assert isclose(float(row['error_pct']), 5*loss.sum()/int(row['n']), abs_tol=1.e-12)
        if clock.isnumeric():
            shots = set(map(int, clock))
            if arm == 'O':
                expected = 8*((0 not in shots)+(4 not in shots))
            else:
                expected = 8*sum(not (use & (shots-{blocked})) for use in ({0, 1}, {3, 4})
                                 for blocked in (0, 1, 3, 4))
            theoretical[arm+'_'+clock] = int((twins != expected).sum())
    assert not detail
    physical = rows('retention.csv')
    # Each row already pools both hidden worlds and all ten slates.
    keys = [(r["arm"], r["law"], r["rig"], r["execution"], r["population"]) for r in physical]
    expected = {(a, l, c, m, p) for a in "RMO" for l in ("F", "D", "FT", "DT")
                for c in "CJ" for m in ("normal", "single") for p in ("all", "release")}
    assert len(keys) == len(expected) and set(keys) == expected
    for row in physical:
        groups = 960 if row['population'] == 'all' else 864
        assert int(row['n']) == groups*10*2*(1 if row['arm'] == 'O' else 4)
        assert not any(int(row[k]) for k in ['invalid', 'excluded', 'empty', 'outside', 'removed', 'groups'])
        assert float(row['max_error']) <= .02
    comparisons = rows('contrasts.csv')
    assert len(comparisons) == 68
    for i, (row, design) in enumerate(zip(comparisons, doc('compare.json'), strict=True)):
        assert row['index'] == str(i) and all(row[k] == str(v) for k, v in design.items())
        a = int(i >= 34)
        degrees = row['endpoint'] == 'twins'
        if row['development'] == 'True':
            assert row['reference'] == refs['best'][row['arm']][row['against']]
        def values(tag, name):
            c = names.index(tag)
            if degrees:
                return data['twins'][a, selected, c]
            return data['loss'][a, selected, c, decoders.index(name)]
        test(values(row['reference'], row['against'])-values(row['clock'], row['reader']),
             row, 864*64*(1 if degrees else 40))
    print('B4518_AUDIT', len(comparisons), 'comparisons, 270 rows,', len(keys), 'safety rows.',
          'Contradictions to static formula:', {k:v for k, v in theoretical.items() if v})


if __name__ == '__main__':
    main()
