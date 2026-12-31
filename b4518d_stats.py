"""B45.18b predeclared, cluster-paired contrasts. Positive favors the first entry."""
from hashlib import sha256
import math
import numpy as np
from b4518d_eyes import CLOCKS, READERS


def family():
    for arm in 'RM':
        for clock in CLOCKS[:4]:
            for method in ['-', 'H', 'J']:
                yield arm, 'A', clock, method, 'S', clock, method
            yield arm, 'A', clock, 'J', 'A', clock, 'K'
        for who in ['H', 'J']:
            for other in (['G', 'B'] if who == 'H' else ['G', 'B', 'H', 'T2', 'E']):
                yield arm, 'A', 'U', who, 'A', 'U', other
            for other in (['G', 'B'] if who == 'H' else ['G', 'B', 'J']):
                yield arm, 'A', 'U', who, 'A', 'Phase', other
        yield arm, 'S', 'U', 'J', 'S', 'U', 'H'


def samples(v, index):
    assert v.shape == (360,) and np.issubdtype(v.dtype, np.integer)
    source = np.random.PCG64([451818, index])
    draws = []
    for _ in range(50):
        need, blocks = 360*400, []
        while need:
            z = source.random_raw(need)
            q = z[z >= 2**64 % 360] % 360
            blocks.append(q)
            need -= len(q)
        draws.append(v[np.concatenate(blocks).reshape(400, 360)].sum(1))
    return np.sort(np.concatenate(draws))


def comparisons(data):
    tests = list(family())
    assert len(set(tests)) == len(tests) == 58
    results = []
    for j, (arm, panel, clock, reader, control, schedule, against) in enumerate(tests):
        twins = reader == '-'
        assert twins == (against == '-')

        def integer(p, c, r):
            key = (data['keep'], 'RM'.index(arm), 'SA'.index(p), CLOCKS.index(c))
            values = data['twins'][key] if twins else data['loss'][key+(READERS.index(r),)]
            return values.astype('i8')*(3 if p == 'S' else 1)

        v = integer(control, schedule, against)-integer(panel, clock, reader)
        scale = 360*192*(1 if twins else 40)
        wins, losses = int((v > 0).sum()), int((v < 0).sum())
        m = wins+losses
        count = min(2**m, 2*sum(math.comb(m, k) for k in range(min(wins, losses)+1)))
        boot = samples(v, j)
        lo, hi, total = int(boot[499]), int(boot[19499]), int(v.sum())
        verdict = 'unresolved'
        if 20*len(tests)*count < 2**m:
            if min(lo, total, wins-losses) > 0:
                verdict = 'better'
            if max(hi, total, wins-losses) < 0:
                verdict = 'worse'
        results.append(dict(index=j, arm=arm, endpoint='twins' if twins else 'error',
            panel=panel, clock=clock, reader=reader, control=control, reference=schedule,
            against=against, net=total, lower=lo, upper=hi, denominator=scale,
            gain_pp=100*total/scale, lower_pp=100*lo/scale, upper_pp=100*hi/scale,
            wins=wins, losses=losses, ties=360-m, p=count/(2**m), verdict=verdict,
            delta_sha256=sha256(v.astype('<i4').tobytes()).hexdigest(),
            bootstrap_sha256=sha256(boot.astype('<i4').tobytes()).hexdigest()))
    return results
