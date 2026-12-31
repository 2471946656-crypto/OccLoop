"""Prespecified examples and descriptive decompositions. No selection among new models."""
import argparse
from base64 import b64encode
from collections import Counter, defaultdict
from hashlib import sha256
import json
import numpy as np
from b4518_core import (LAWS, ROOT, SIZE, RIGS, TIMES, STATIC, READERS, CLOCKS,
                        load, scene, path, same, parts, require, dump)
from b4518_runtime import camera
from b4518_score import label, independent_choice, csv_file


def compress(image):
    flat = image.ravel()
    index = np.flatnonzero(flat)
    payload = index.astype('<u2').tobytes()+flat[index].tobytes()
    return b64encode(payload).decode('ascii')


def example(raw, pred, law, j, slot, k, c, truth, kind, arm):
    key = tuple(np.unravel_index(slot, (SIZE, 2, 2, 9)))
    i, rig, mode, event = key
    base = dict(kind=kind, arm=arm, law=law, group=int(j*SIZE+i), seed=int(raw['seed'][i]),
                rig=RIGS[rig], execution=int(mode), reversal=int(raw['flip'][i]) if mode else 0,
                event=int(event), trigger=float(TIMES[(5, 6, 8, 9)[event % 4]]),
                chosen=STATIC[k], alternate=STATIC[c], images=[], examples=[])
    library = {}
    for index in (k, c):
        record = dict(slate=STATIC[index], world=[])
        frames = []
        for w in (0, 1):
            packet = camera(raw, *key, w, index)
            q = int(pred['address'][(*key, w, index)])
            mask = int(pred['mask'][(*key, w, index)])
            bits = pred['policies'][(*key, w, index)]
            t = int(truth[slot, w, index])
            values = []
            for pair in packet['gray']:
                identity = pair.tobytes()
                if identity not in library:
                    library[identity] = len(base['images'])
                    base['images'].append([compress(image) for image in pair])
                values.append(library[identity])
            frames.append(packet['gray'])
            record['times'] = packet['times'].tolist()
            record['world'].append(dict(frames=values, mask=mask, truth=t, query=q+5,
                sha256=sha256(packet['gray'].tobytes()).hexdigest(),
                H=int(bits[-1, 0]), B=int(bits[1, 0]), G=bits[0].astype(int).tolist()))
        record['difference'] = (frames[0] != frames[1]).sum((1, 2, 3)).tolist()
        assert record['world'][0]['truth'] != record['world'][1]['truth']
        base['examples'].append(record)
    c0, c1 = base['examples']
    assert (sum(c0['difference']) == 0) == (kind == 'miss')
    if kind == 'rescue':
        assert not sum(c1['difference'])
        assert all(d['H'] == d['truth'] for d in c0['world'])
    elif kind == 'miss':
        assert sum(c1['difference']) > 0
    else:
        assert any(d['H'] != d['truth'] for d in c0['world'])
    return base


def proof():
    """Diagnostic on the paired world generator. No reading of a future frame for inference."""
    summary = Counter()
    for first, last in [('F', 'D'), ('FT', 'DT')]:
        for j in range(24):
            a, b = scene('test', first, j), scene('test', last, j)
            same(a['keep'], b['keep'])
            same(a['seed'], b['seed'])
            same(a['hom'], b['hom'])
            same(a['width'], b['width'])
            same(a['polarity'], b['polarity'])
            for i in np.flatnonzero(a['keep']):
                summary['group_conditions'] += 1
                summary['shared_history'] += int(np.array_equal(a['white'][i], b['white'][i]))
                for rig in (0, 1):
                    for mode in (0, 1):
                        # Same frame weight and noise. Both worlds have the same prefix at pivots.
                        entry_f = camera(a, i, rig, mode, 4, 0, 2)['gray'][:6]
                        entry_r = camera(a, i, rig, mode, 0, 0, 2)['gray'][:6]
                        entry_d = camera(b, i, rig, mode, 7, 0, 2)['gray'][:6]
                        entry_l = camera(b, i, rig, mode, 3, 0, 2)['gray'][:6]
                        summary['pairs'] += 1
                        summary['D_six_shared_R_M'] += int(np.array_equal(entry_d, entry_l))
                        summary['F_M_D_sixth_shared'] += int(np.array_equal(entry_f[5], entry_d[5]))
                        summary['F_R_D_sixth_shared'] += int(np.array_equal(entry_r[5], entry_d[5]))
                        summary['F_D_entry_shared'] += int(np.array_equal(entry_f[4], entry_d[4]))
                        summary['F_M_D_all_six_shared'] += int(np.array_equal(entry_f, entry_d))
    return dict(summary)


def main(lock):
    assert require('bound') == lock
    best = json.loads((ROOT/'develop.json').read_bytes())['best']
    group = load(ROOT/'groups.npz')
    found, effect, pivotal = {}, defaultdict(Counter), defaultdict(Counter)
    for law, j in parts('test'):
        raw, pred = scene('test', law, j), load(path('test', law, j, 'out'))
        twin, loss, _, _, _, _ = label(raw, pred)
        selected = independent_choice(pred, law).reshape(-1, 2, 18)
        n = len(twin)
        ids = np.arange(n)
        released = raw['keep'].repeat(36)
        event = np.tile(np.arange(9), SIZE*4)
        # Actual measured order at the exit defines each world's bit.
        # Reversing the exposure order is permitted even at this last slot.
        truth = []
        from b4518_core import feed, roster, SLOTS
        i, rig, mode, e, w = roster()
        entry = pred['prefix'][i, rig, 4]
        def orient(value, time):
            ref = raw['actual'][i, w][:, time]
            return ((ref[:, 1]-ref[:, 0])*(value[:, 1]-value[:, 0])).sum(1) < 0
        for row in SLOTS:
            last = feed(raw['link'], raw['flip'], i, rig, mode, e, w, row)[:, -1]
            truth.append(orient(entry, 4) ^ orient(pred['tail'][last], 10))
        truth = np.column_stack(truth).reshape(n, 2, 10)
        same(truth[:, 0], ~truth[:, 1])
        def track(which):
            s = selected[:, :, CLOCKS.index(which)]
            exact = (s[:, 0] == s[:, 1]) & twin[ids, s[:, 0]]
            wrong = loss.reshape(n, 2, 10, 5)[ids[:, None], np.arange(2), s].sum(1)
            assert (wrong[exact] == 20).all()
            return s, exact, wrong
        chosen, coupled, cost = track('C')
        other = 7-chosen[:, 0]  # bridge indices 2 and 5
        same_request = chosen[:, 0] == chosen[:, 1]
        cases = dict(rescue=same_request & ~coupled & twin[ids, other] & (cost[:, -1] == 0),
                     miss=same_request & coupled & ~twin[ids, other],
                     residual=same_request & ~coupled & (cost[:, -1] > 0))
        for a, arm in enumerate('RM'):
            include = released & (event//4 == a)
            for kind, hits in cases.items():
                which = np.flatnonzero(hits & include)
                if len(which) and (arm, kind) not in found:
                    v = int(which[0])
                    found[arm, kind] = example(raw, pred, law, j, v, int(chosen[v, 0]),
                        int(other[v]), truth, kind, arm)
            active = ('014', '034', 'Memory', 'Fisher', 'Rule', 'Prefix', 'Phase', 'C')
            for method in active:
                pick, tied, _ = track(method)
                focus = include & (event % 4 == (0 if law[0] == 'F' else 3))
                same(pick[focus, 0], pick[focus, 1])
                failed = focus & (pick[:, 0] == (5 if law[0] == 'F' else 2))
                info = pivotal[arm, method, law]
                info.update(eligible=int(focus.sum()), wrong_side=int(failed.sum()),
                            paired_twins=int(tied[include].sum()), exceptions=int((failed != tied)[include].sum()))
            for d, name in enumerate(READERS):
                for compare in dict.fromkeys([best[arm][name], *active[:-1], 'Old']):
                    _, previous, initial = track(compare)
                    for old, new in [(1, 0), (0, 1), (1, 1), (0, 0)]:
                        idx = include & (previous == old) & (coupled == new)
                        info = effect[arm, name, compare, old, new]
                        info.update(pairs=int(idx.sum()), previous20=int(initial[idx, d].sum()),
                                    current20=int(cost[idx, d].sum()))
        if j == 23:
            print('MECHANISM', law, len(found), flush=True)
    out = []
    for (arm, name, clock, t0, t1), v in effect.items():
        out.append(dict(arm=arm, reader=name, reference=clock, preselected=best[arm][name] == clock,
                        before_twin=t0, after_twin=t1, **v, gain20=v['previous20']-v['current20']))
    for a, arm in enumerate('RM'):
        for d, tag in enumerate(READERS):
            for clock in set(k[2] for k in effect if k[:2] == (arm, tag)):
                select = [v for v in out if (v['arm'], v['reader'], v['reference']) == (arm, tag, clock)]
                assert len(select) == 4 and sum(v['pairs'] for v in select) == 864*64
                for k, code in [('previous20', clock), ('current20', 'C')]:
                    assert sum(v[k] for v in select) == group['loss'][a, group['keep'], CLOCKS.index(code), d].sum()
    csv_file('transitions.csv', out)
    csv_file('pivotal.csv', [dict(arm=a, clock=c, law=l, **v) for (a, c, l), v in pivotal.items()])
    casebook = [found.get((arm, kind), dict(arm=arm, kind=kind, missing=True))
                for arm in 'RM' for kind in ('rescue', 'miss', 'residual')]
    dump(ROOT/'cases.json', dict(manifest=lock, cases=casebook))
    review = proof()
    dump(ROOT/'evidence.json', dict(manifest=lock, mismatches=sum(v['exceptions'] for v in pivotal.values()),
         available=len(found), **review))
    print('EXAMPLES', len(found), review, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', required=True)
    main(parser.parse_args().lock)
