"""Independent recomputation of the declared family and operating-point table."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
import numpy as np
from b4518_core import ROOT, REPO, load, same, digest, dump

HERE = ROOT/'dual'
CLOCK = ['014', '034', 'U', 'Phase', 'C', 'V']
METHOD = ['G', 'B', 'H', 'K', 'J', 'T', 'T2', 'E']


def read(name):
    with (HERE/name).open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def fixed():
    requests = set()
    for c in CLOCK[:4]:
        requests.update([('A', c, who, 'S', c, who) for who in ['-', 'H', 'J']])
        requests.add(('A', c, 'J', 'A', c, 'K'))
    for a, b, c in product(('J', 'H'), ('U', 'Phase'), ('G', 'B')):
        requests.add(('A', 'U', a, 'A', b, c))
    requests.update([('A', 'U', 'J', 'A', 'U', q) for q in ('H', 'T2', 'E')])
    requests.add(('A', 'U', 'J', 'A', 'Phase', 'J'))
    requests.add(('S', 'U', 'J', 'S', 'U', 'H'))
    assert len(requests) == 29
    return {(arm, *r) for arm in 'RM' for r in requests}


def paired(row, group, number):
    def vector(prefix, c, m):
        idx = ('RM'.index(row['arm']), 'SA'.index(prefix), CLOCK.index(c))
        key = (slice(None), *idx)
        a = group['twins'][key] if m == '-' else group['loss'][key+(METHOD.index(m),)]
        return a[group['keep']].astype('i8')*dict(A=1, S=3)[prefix]
    x = vector(row['panel'], row['clock'], row['reader'])
    z = vector(row['control'], row['reference'], row['against'])
    delta = np.subtract(z, x)
    denom = 69120*(1 if row['reader'] == '-' else 40)
    assert int(row['denominator']) == denom
    assert int(row['index']) == number
    assert row['endpoint'] == ('twins' if row['reader'] == '-' else 'error')
    assert sha256(delta.astype('<i4').tobytes()).hexdigest() == row['delta_sha256']
    lt, eq, gt = (int(np.count_nonzero(v)) for v in (z < x, z == x, z > x))
    assert (gt, lt, eq) == tuple(int(row[k]) for k in ('wins', 'losses', 'ties'))
    term = total = 1
    for k in range(1, min(gt, lt)+1):
        term = term*(gt+lt+1-k)//k
        total += term
    p = min(1., 2*total/(1 << (gt+lt)))
    assert p == float(row['p'])
    # Recompute using whole sets of bootstrap count vectors.
    gen = np.random.PCG64([451818, number])
    boot = []
    for j in range(100):
        bits = gen.random_raw(72000)
        # None of the frozen draws may have entered the rejection strip.
        assert int(bits.min()) >= (1 << 64) % 360
        keys = (bits % 360).astype(int)+np.repeat(360*np.arange(200), 360)
        counts = np.bincount(keys, minlength=72000).reshape(200, 360)
        boot.extend((counts@delta).tolist())
    boot.sort()
    assert sha256(np.array(boot, '<i4').tobytes()).hexdigest() == row['bootstrap_sha256']
    for name, key, value in [('net', 'gain_pp', sum(map(int, delta))),
                             ('lower', 'lower_pp', boot[499]), ('upper', 'upper_pp', boot[19499])]:
        assert int(row[name]) == value
        assert abs(float(row[key])-100*value/denom) < 1.e-12
    outcome = 'unresolved'
    if p < .05/58:
        if gt > lt and delta.sum() > 0 and boot[499] > 0:
            outcome = 'better'
        if gt < lt and delta.sum() < 0 and boot[19499] < 0:
            outcome = 'worse'
    assert row['verdict'] == outcome


def check(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    for path, sha in json.loads((HERE/'bound.json').read_bytes()).items():
        assert digest(REPO/path) == sha
    g = load(HERE/'groups.npz')
    for k, v in load(HERE/'design.npz').items():
        same(g[k], v)
    meta = json.loads((HERE/'summary.json').read_bytes())
    assert meta['lock'] == lock and meta['clocks'] == CLOCK and meta['readers'] == METHOD
    panels = set(product('RM', 'SA', CLOCK, METHOD))
    for row in read('results.csv'):
        a, p, c, m = (row[k] for k in ('arm', 'panel', 'clock', 'reader'))
        panels.remove((a, p, c, m))
        key = (g['keep'], 'RM'.index(a), 'SA'.index(p), CLOCK.index(c))
        def amount(field, vector=False):
            z = key+(METHOD.index(m),) if vector else key
            return sum(map(int, g[field][z]))
        n = dict(S=46080, A=138240)[p]
        assert int(row['pairs'])*2 == int(row['n']) == n
        loss, twins = amount('loss', True), amount('twins')
        assert abs(5*loss/n-float(row['error_pct'])) < 1.e-12
        assert abs(200*twins/n-float(row['twin_pct'])) < 1.e-12
        assert int(row['expected20']) == loss == 19*int(row['accurate'])+int(row['inaccurate'])
        assert int(row['residual20']) == loss-20*twins >= 0
        for scalar in ('twins', 'late', 'left', 'right', 'hits', 'query_true', 'dual',
                       'failed', 'fallback', 'empty', 'unavailable', 'fused_excluded',
                       'forced_false', 'protected_excluded'):
            assert int(row[scalar]) == amount(scalar)
        for vector in ('accurate', 'inaccurate', 'fallback20', 'original20', 'original_changed'):
            if vector.startswith('original') and m not in ('G', 'B', 'H'):
                assert row[vector] == ''
            else:
                assert int(row[vector]) == amount(vector, True)
        if c in ('014', '034'):
            assert amount('left') == amount('right') == n*3//4
            assert amount('hits') == (n*3//4 if p == 'S' else n//2)
    assert not panels
    for name, take in [('all', np.ones(400, bool)), ('released', g['keep'])]:
        safety = [r for r in read('safety.csv') if r['subset'] == name]
        assert len(safety) == 40
        part = meta[name]
        assert int(take.sum()) == part['groups']
        assert int(g['failure'][take].sum()) == part['failing_groups']
        assert max(float(r['max_error']) for r in safety) == part['max_error']
        for k in ('packets', 'invalid', 'alarm', 'excluded', 'outside', 'failed', 'paths', 'erased'):
            assert sum(int(r[k]) for r in safety) == part[k]
        if not part['failing_groups']:
            assert abs((1-part['upper95_if_zero'])**part['groups']-.05) < 1.e-12
        else:
            assert part['upper95_if_zero'] is None
    requests = fixed()
    for index, row in enumerate(read('contrasts.csv')):
        requests.remove(tuple(row[k] for k in ['arm', 'panel', 'clock', 'reader',
                                             'control', 'reference', 'against']))
        paired(row, g, index)
    assert not requests
    files = ['groups.npz', 'results.csv', 'contrasts.csv', 'safety.csv', 'summary.json']
    dump(HERE/'tables.json', dict(lock=lock, comparisons=58, rows=192,
                                  hashes={name:digest(HERE/name) for name in files}))
    print('DUAL_TABLES', 58, 192)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    check(ap.parse_args().lock)
