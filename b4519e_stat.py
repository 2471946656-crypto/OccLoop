"""Independent fit and released statistical audit. Read numerical records, no clock/scorer imports."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
HERE = ROOT/'b45/timing/riskshift'
same = np.testing.assert_array_equal
LABELS = ['F0', 'F1', 'D0', 'D1', 'N0', 'N1', 'K0', 'K1']


def read(name):
    return json.loads((HERE/(name+'.json')).read_bytes())


def rows(name):
    with (HERE/(name+'.csv')).open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def check_ids(data, split, shard=None):
    base, tag, blocks = {'fit':(1484200000, 13, 12), 'dev':(1484700000, 14, 4),
                         'test':(1485200000, 15, 8)}[split]
    for block in range(blocks) if shard is None else [2*shard, 2*shard+1]:
        def rng(k):
            return np.random.default_rng([k, tag, block])
        start = block*20 if shard is None else (block%2)*20
        ix = np.arange(start, start+20)
        seed = base+block*100+rng(451801).permutation(20)
        same(seed, data['seed'][ix])
        same([np.random.default_rng([451803, int(s)]).integers(1, 5) for s in seed], data['flip'][ix])
        allowed = rng(451802).permutation(20) < 18
        same(allowed, data['keep'][ix])
        same(bool((block//2) % 2), data['degraded'][ix])
        for field, k in [('common', 451805), ('short', 451804)]:
            if field == 'short' and split == 'test':
                continue
            ids = list(rng(k).permutation(np.flatnonzero(allowed))[:9])+[np.flatnonzero(~allowed)[0]]
            same(np.sort(ids), np.flatnonzero(data[field][ix]))


def training():
    rule = read('timing')
    assert len(rule['files']) == 31
    for f, h in rule['files'].items():
        assert sha256((ROOT/f).read_bytes()).hexdigest() == h, f
    counts = np.zeros((3, 192, 3), dtype=int)
    records, seeds = [], []
    for name, shards in [('fit', 6), ('dev', 2)]:
        size, failed = 0, 0
        for j in range(shards):
            for t, kind in enumerate('FRS'):
                with np.load(HERE/f'{name}_{j:02d}_{kind}.npz', allow_pickle=False) as a:
                    check_ids(a, name, j)
                    if not t:
                        seeds.extend(a['seed'])
                    size += a['z'].size
                    failed += a['guard'].any(-1).sum()
                    x = a['x'][a['z']]
                    pair = a['pair'][a['z']].astype('i4')
                idx = np.zeros(len(x), int)
                for v, thresholds, mul in zip(x.T, [[4, 8, 12, 20, 35], [6, 15, 35],
                                                     [50, 90, 120], [8]], [32, 8, 2, 1], strict=True):
                    for lim in thresholds:
                        idx += mul*(v >= lim*1000)
                diff = pair[:, 1]-pair[:, 0]
                plus = np.maximum(diff, 0)@np.array([19, 1])
                minus = np.maximum(-diff, 0)@np.array([19, 1])
                if name == 'fit':
                    np.add.at(counts[t], idx, np.stack([np.ones(len(idx), int), plus, minus], 1))
                else:
                    records.append(np.column_stack([x, idx, plus-minus, np.full(len(x), t)]))
        assert failed == rule[name+'_failures'] and size == 3*shards*40*512
    assert len(set(seeds)) == len(seeds) == 320
    same(counts, rule['events'])
    g, f, w, _, idx, net, t = np.concatenate(records).T
    scans = rows('scan')
    assert len(scans) == 100
    for name in ['Gap', 'Pair', 'Shield']:
        options = []
        for item in [r for r in scans if r['method'] == name]:
            tau, delta, cost = [int(item[k]) for k in ('tau', 'delta', 'penalty')]
            use = (g >= tau*1000) & (f >= delta*1000) & (w <= 120000)
            if cost:
                for k in [1, 2]:
                    v = counts[0]+counts[k]
                    use &= v[idx, 1] > cost*v[idx, 2]
            a, b, c = [int(net[(t == k) & use].sum()) for k in range(3)]
            same([a, b, c], [int(item['gain20_'+s]) for s in 'FRS'])
            key = [min(a+b, a+c), 2*a+b+c, -int(use.sum()), tau, delta+cost]
            same(key[:3], [int(item['worst20']), int(item['sum20']), -int(item['advances'])])
            valid = min(b, c) >= -800
            assert valid == bool(int(item['admissible']))
            if valid:
                options.append((key, item))
        selected = max(options, key=lambda pair:pair[0])[1]
        assert int(selected['selected']) == 1
        assert all(selected[k] == str(v) for k, v in rule['selected'][name].items())
    print('RISK_REFIT', len(seeds), len(scans))
    return np.array(seeds)


def counters(g, meta):
    names = meta['clocks']
    heads = meta['heads']
    assert meta['laws'] == LABELS and len(names) == 13 and len(heads) == 27
    keep = g['keep']
    totals = {}
    for line in rows('results'):
        label = line['subset']
        if label not in totals:
            select = keep.copy()
            if label in ['Independent', 'Common']:
                select &= g['common'] == (label == 'Common')
            if label in ['Standard', 'Degraded']:
                select &= g['degraded'] == (label == 'Degraded')
            # Explicit panel concatenation, including the same F three times for the macro.
            pick = {'FD':[0, 1, 2, 3], 'FN':[0, 1, 4, 5], 'FK':[0, 1, 6, 7],
                    'Unique':list(range(8)), 'Long':[0, 2, 0, 4, 0, 6], 'Short':[1, 3, 1, 5, 1, 7]}
            if label in LABELS:
                use = [LABELS.index(label)]
            elif label in list('FDNK'):
                use = [LABELS.index(label+'0'), LABELS.index(label+'1')]
            else:
                use = pick.get(label, pick['FD']+pick['FN']+pick['FK'])
            div = 3 if len(use) in [6, 12] else 1
            summary = dict(unit=20*div, n=512*int(select.sum())*len(use)//div, seeds=g['seed'][select])
            for k in ['score', 'recover', 'damage', 'wait', 'bounds', 'native_miss', 'spent', 'bins']:
                summary[k] = g[k][select][:, use].sum(1)
            totals[label] = summary
        a = totals[label]
        j, k = names.index(line['clock']), heads.index(line['reader'])
        def total(key):
            return a[key][:, j, k].sum()
        v = total('score')
        d = a['score'][:, names.index('Z'), k]-a['score'][:, j, k]
        for key, val in dict(wrong=v, recovered=total('recover'), harmed=total('damage'),
                             better=(d > 0).sum(), worse=(d < 0).sum(), worst=d.min(),
                             late=a['wait'][:, j].sum(), native_miss=a['native_miss'][:, j].sum(),
                             n=a['n'], unit=a['unit'], worst_seed=a['seeds'][d.argmin()]).items():
            assert int(line[key]) == val, (label, key)
        assert abs(float(line['pct'])-100*v/(a['unit']*a['n'])) < 1.e-12
    assert len(totals) == 23 and len(rows('results')) == 23*13*27
    for line in rows('paired'):
        a = totals[line['subset']]
        i = np.flatnonzero(a['seeds'] == int(line['seed'])).item()
        same([int(line[k]) for k in names], a['score'][i, :, heads.index(line['reader'])])
        assert a['unit'] == int(line['unit']) and a['n'] == int(line['n'])*144
    for line in rows('bounds'):
        a = totals[line['subset']]
        values = a['bounds'][:, names.index(line['clock'])].sum(0)
        same(values, [int(line[k]) for k in meta['columns']])
    for line in rows('spent'):
        a = totals[line['subset']]
        values = a['spent'][:, names.index(line['clock']), int(line['faults_at_six'])].sum(0)
        same(values, [int(line[k]) for k in ['advances', 'rescue20', 'harm20']])
    return totals


def decisions(by, meta):
    names, heads = meta['clocks'], meta['heads']
    table = rows('contrasts')
    assert len(table) == 36
    def vector(x, label):
        policy, head = x.split('-')
        return by[label]['score'][:, names.index(policy), heads.index(head)]
    status, gain = [], []
    for i, r in enumerate(table):
        label = r['subset']
        ref, act = r['reference'], r['method']
        fixed = 16 <= i < 32
        main = 'Fixed' if fixed else 'Joint'
        assert act == 'Shield-'+main and int(r['index']) == i
        if i < 32:
            j = i % 16
            order = '014 034 I A6 Mean Peak Gap Pair Pooled Open I A6 I A6 I A6'.split()
            assert ref == order[j]+'-'+main
            assert label == ('Macro' if j < 10 else ['FD', 'FN', 'FK'][(j-10)//2])
        else:
            assert ref == 'Shield-'+['G', 'B', 'Fixed', 'V'][i-32] and label == 'Macro'
        d = vector(ref, label)-vector(act, label)
        assert sha256(d.astype('<i8').tobytes()).hexdigest() == r['paired']
        wins, losses = int((d > 0).sum()), int((d < 0).sum())
        n = wins+losses
        term = 2.**(-n)
        tail = term
        for k in range(1, min(wins, losses)+1):
            term *= (n+1-k)/k
            tail += term
        p = min(2*tail, 1.)
        assert math.isclose(float(r['p']), p, rel_tol=1.e-12)
        rng = np.random.default_rng([451940, i])
        sims = sum(rng.choice(sub, (20000, 36)).sum(1) for sub in np.split(d, 4))
        quants = np.partition(sims, [499, 19499])[[499, 19499]]
        same(quants, [int(r['low']), int(r['high'])])
        same([wins, losses, 144-n, d.sum(), d.min()],
             [int(r[x]) for x in ['wins', 'losses', 'ties', 'net', 'worst']])
        verdict = 'unresolved'
        if p*36 < .05 and np.all(quants > 0) and d.sum() > 0 and wins > losses:
            verdict = 'better'
        if p*36 < .05 and np.all(quants < 0) and d.sum() < 0 and wins < losses:
            verdict = 'worse'
        assert verdict == r['verdict']
        status.append(verdict == 'better')
        gain.append(d.sum())
    for k in 'DNK':
        v = vector('Shield-Joint', k)-vector('Z-Joint', k)
        assert meta['limits'][k] == (v.sum() <= 20*144)
    assert meta['tail'] == ((vector('Shield-Joint', 'Macro')-vector('Z-Joint', 'Macro')).max() <= 240)
    assert meta['panels'] == (min(gain[10:16]) >= 0)
    ok = (all(status[2:4]) and meta['panels'] and all(meta['limits'].values())
          and meta['all']['group_failure'] == 0)
    strong = ok and all(status[4:8]) and all(status[18:24])
    assert (meta['passed'], meta['stronger'], meta['attribution']) == (ok, strong,
                                                                       strong and all(status[8:10]))


def calibration(by):
    v = np.asarray(read('timing')['events'])
    pooled = v[0]+.5*v[1]+.5*v[2]
    probs = pooled[:, 1:]/(20*(pooled[:, :1]+2))
    for line in rows('calibration'):
        a = by[line['subset']]
        div = a['unit']//20
        k = int(line['event'] == 'harm')
        values = a['bins'][:, :, int(line['sample'] == 'Advance')].sum(0)
        p, n, y = probs[:, k], values[:, 0], values[:, 1+k]/20
        assert int(line['count']) == n.sum()
        for field, val in [('predicted', (p*n).sum()/div), ('observed', y.sum()/div),
                           ('brier', (((1-p)**2*y+(n-y)*p**2).sum()/max(n.sum(), 1))),
                           ('cell_ece', abs(p*n-y).sum()/max(n.sum(), 1))]:
            assert abs(float(line[field] or 0)-val) < 1.e-9


def verify(lock):
    if not __debug__ or sha256((HERE/'bound.json').read_bytes()).hexdigest() != lock:
        raise ValueError('Require validation lock')
    for f, h in read('bound').items():
        assert sha256((ROOT/f).read_bytes()).hexdigest() == h
    g = dict(np.load(HERE/'groups.npz', allow_pickle=False))
    check_ids(g, 'test')
    assert len(np.unique(np.r_[training(), g['seed']])) == 480
    meta = read('summary')
    assert lock == meta['lock']
    for label in ('all', 'released'):
        item = meta[label]
        use = g['keep'] if label == 'released' else g['seed'] > 0
        people = [r for r in rows('safety') if r['subset'] == label]
        assert len(people) == 64 and item['group_failure'] == g['failure'][use].sum()
        for k in ['alarm', 'erased', 'failed', 'invalid', 'excluded', 'outside', 'packets', 'paths']:
            assert sum(int(r[k]) for r in people) == item[k]
        assert float(item['max_error']) == max(float(r['max_error']) for r in people)
    by = counters(g, meta)
    decisions(by, meta)
    calibration(by)
    print('RISK_STATISTICS', len(rows('results')), len(rows('paired')), len(rows('contrasts')))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock')
    args = ap.parse_args()
    if args.lock:
        verify(args.lock)
    else:
        training()
