"""Descriptive mechanisms on frozen answers. No new policies or optimization.

Hold one camera's fault window fixed, move the other, then exchange
counterfactual schedules. The two couplings reuse the same trials.
"""
import argparse
from collections import Counter, defaultdict
from itertools import product
import numpy as np
from b4518_core import ROOT, load, dump, same
from b4518d_eyes import HERE, MENU, SHAPE, CLOCKS, READERS
from b4518d_score import bank, symbols, table


def index_bytes(raw, alphabet):
    """Intern individual camera bytes across the two laws for the same render."""
    n, loc, values = raw['counts'].ravel(), raw['index'], raw['pixels']
    offsets = np.r_[0, n.cumsum(dtype='i8')]
    labels = []
    for b, e in zip(offsets[:-1], offsets[1:], strict=True):
        code = loc[b:e].astype('<i4').tobytes(), values[b:e].tobytes()
        labels.append(alphabet.setdefault(code, len(alphabet)))
    a = np.asarray(labels).reshape(-1, 2)
    # The raw id of a stereo pair never stands in for one of its planes.
    u = symbols(raw).ravel()
    v = a.ravel()
    assert len(set(zip(u, v))) == len(np.unique(u)) == len(np.unique(v))
    return a


def signatures(f, d, stats):
    """With F and D both allowed, do opposite labels have a shared clean signature?"""
    alphabet = {}
    a, b = [index_bytes(x, alphabet) for x in (f, d)]
    for k in ('width', 'hom', 'seed', 'polarity', 'white', 'flip'):
        same(f[k], d[k])
    same(f['entry'], d['stop'])
    for name, own, other, slots in [('F', a[f['link']], b[d['link']], [0, 1]),
                                    ('D', b[d['link']], a[f['link']], [3, 4])]:
        for t in slots:
            for w in (0, 1):
                # Fixed group, rig, photometry and eye. Both polarities are
                # allowed even though only one is applied to a given shot.
                own_id = own[:, :, :, w, t]
                alternatives = np.concatenate([own[:, :, :, [1-w, 2, 3], t],
                                                other[:, :, :, :4, t]], axis=3)
                equal = own_id[:, :, :, None, None, :] == alternatives[:, :, None, :, :, :]
                seen = equal.any((3, 4))
                stats[name+'_tests'] += seen.size
                stats[name+'_shared'] += int(seen.sum())
                if t in (0, 4):
                    stats['mandatory_tests'] += seen.size
                    stats['mandatory_shared'] += int(seen.sum())
    return a, b


def roll(raw, out, book, case):
    i, r, mode, arm, left, right, world = case
    m, n = len(i), len(READERS)
    x = out['prefix'][i, r, 4]
    y = raw['actual'][i, world, 4]
    start = ((x[:, 0]-x[:, 1])*(y[:, 0]-y[:, 1])).sum(1) < 0
    records = defaultdict(list)
    for k, slots in enumerate(MENU):
        ids = out['lookup'][k]
        frame = out['key'][ids]
        token = book[frame, np.arange(2)]
        reversed_at = ((mode[:, None] != 0) & (raw['flip'][i, None] == np.arange(1, 5)))
        clean = raw['link'][i[:, None], r[:, None], reversed_at.astype(int),
                            world[:, None], slots[5:]-5]
        delta = token != book[clean]
        assert not delta[:, 3].any() and (delta.sum(1) <= 1).all()
        true = raw['actual'][i, world, 10]
        measured = out['tail'][ids[:, 3]]
        stop = ((true[:, 0]-true[:, 1])*(measured[:, 0]-measured[:, 1])).sum(1) < 0
        target = start ^ stop
        q = out['address'][:, k]
        bit = reversed_at[np.arange(m), q].astype(int)
        missed = target[:, None, None] != out['policies'][:, k]
        loss = np.where(bit[:, None], 19*missed[:, :, 1]+missed[:, :, 0],
                        19*missed[:, :, 0]+missed[:, :, 1])
        assert loss.shape == (m, n)
        records['error'].append(loss.astype(int))
        records['actual'].append(delta.any(1))
        records['pixels'].append(token)
        records['target'].append(target)
    same(records['target'][0], records['target'][1])
    assert (records['target'][0][::2] != records['target'][0][1::2]).all()
    return {key:np.stack(value, 1) for key, value in records.items()}


def couple(raw, out, rec, case, totals, damage):
    i, r, mode, arm, left, right, world = case
    keep = raw['keep'][i]
    assert np.all(world[::2] == 0) and np.all(world[1::2] == 1)
    y = rec['error']
    clocks = out['choice']
    for c, name in enumerate(CLOCKS):
        old = clocks[:, c]
        take = (np.arange(len(i)), old)
        actual = rec['actual'][take]
        measured = rec['pixels'][take]
        loss = y[take]
        twin = ((old[::2] == old[1::2]) & (measured[::2] == measured[1::2]).all((1, 2)))
        for a, tag in enumerate('RM'):
            for p, panel in enumerate('SA'):
                active = keep & (arm == a) & ((left != right) == p)
                amount = actual[active].sum(1)
                d = damage[tag, panel, name]
                d.update(n=len(amount), pixel_left=int(actual[active, 0].sum()),
                         pixel_right=int(actual[active, 1].sum()))
                for z in range(3):
                    d[f'changed{z}'] += int((amount == z).sum())
                    for method, val in zip(READERS, loss[active][amount == z].sum(0), strict=True):
                        d[f'{method}_changed{z}_20'] += int(val)
            split = np.flatnonzero(keep & (arm == a) & (left != right))
            for h, fixed in enumerate([left, right]):
                sync = np.ravel_multi_index((i, r, mode, arm, fixed, fixed, world), SHAPE)[split]
                same(sync[::2]+1, sync[1::2])
                assert ((split[::2] % 2) == 0).all() and ((sync[::2] % 2) == 0).all()
                origin, moved = old[sync], old[split]
                aa, ss = loss[split], loss[sync]
                at_s = y[split, origin]
                st_a = y[sync, moved]
                was = twin[sync[::2]//2]
                now = twin[split[::2]//2]
                broken = was & ~now
                only = np.repeat(broken, 2)
                assert (ss[only].reshape(-1, 2, len(READERS)).sum(1) == 20).all()
                pp = aa[only].reshape(-1, 2, len(READERS)).sum(1)
                for j, reader in enumerate(READERS):
                    d = totals[tag, name, 'LR'[h], reader]
                    d.update(n=len(sync), switches=int((origin != moved).sum()),
                             s20=int(ss[:, j].sum()), a20=int(aa[:, j].sum()),
                             observations_A_clock_S20=int(at_s[:, j].sum()),
                             observations_S_clock_A20=int(st_a[:, j].sum()),
                             previously_same=int(was.sum()), now_same=int(now.sum()),
                             separated=int(broken.sum()), merged=int((~was & now).sum()),
                             separated20=int(pp[:, j].sum()), both_correct=int((pp[:, j] == 0).sum()),
                             both_wrong=int((pp[:, j] == 40).sum()),
                             one_wrong=int((pp[:, j] == 20).sum()),
                             improved20=int((ss[:, j]-aa[:, j]).clip(min=0).sum()),
                             harmed20=int((aa[:, j]-ss[:, j]).clip(min=0).sum()))


def protection(raw, out, rec, case, law, summary):
    """Separate raw ranking, old fused exclusions and the shared final set."""
    i, rig, mode, arm, left, right, _ = case
    for c, name in enumerate(CLOCKS):
        schedule = out['choice'][:, c]
        item = (np.arange(len(i)), schedule)
        predicted = out['raw'][item]
        y = rec['target'][item]
        question = out['address'][item]
        state = (mode == 1) & (raw['flip'][i] == question+1)
        error = predicted != y[:, None, None]
        raw_cost = np.where(state[:, None], error[:, :, 1]*19+error[:, :, 0],
                            error[:, :, 0]*19+error[:, :, 1]).astype(int)
        final_cost = rec['error'][item]
        native, common = out['native'][item], out['mask'][item]
        empty = ~np.isin(native, [1, 2, 3])
        lost = (native & (1 << y)) == 0
        risky = lost & ~empty
        outside = (common & (1 << y)) == 0
        for ai, pi in product(range(2), repeat=2):
            full = raw['keep'][i] & (arm == ai) & ((left != right) == pi)
            for level, sel in [('all', full), ('F', full & (law[0] == 'F')),
                               ('D', full & (law[0] == 'D')), ('normal', full & (len(law) == 1)),
                               ('degraded', full & (len(law) == 2)), ('nominal', full & (rig == 0)),
                               ('shifted', full & (rig == 1)), ('as_planned', full & (mode == 0)),
                               ('reversed', full & (mode == 1))]:
                if not sel.any():
                    continue
                d = summary['RM'[ai], 'SA'[pi], name, level]
                d.update(n=int(sel.sum()), fused_lost=int(lost[sel].sum()),
                         fallback=int(empty[sel].sum()), fused_wrong_only=int(risky[sel].sum()),
                         joint_lost=int(outside[sel].sum()), joint_dual=int((common[sel] == 3).sum()))
                delta = raw_cost[sel]-final_cost[sel]
                for key, values in [('before20', raw_cost[sel]), ('after20', final_cost[sel]),
                                    ('gain20', delta.clip(min=0)), ('harm20', (-delta).clip(min=0)),
                                    ('fused_wrong_only20', final_cost[sel & risky])]:
                    for reader, num in zip(READERS, values.sum(0), strict=True):
                        d[f'{reader}_{key}'] += int(num)


def strata(group, summary):
    rows = {}
    for (a, p, c, level), d in summary.items():
        assert d['fallback']+d['fused_wrong_only'] == d['fused_lost']
        if level == 'all':
            ix = group['keep'], 'RM'.index(a), 'SA'.index(p), CLOCKS.index(c)
            assert d['fused_lost'] == group['fused_excluded'][ix].sum()
            for j, tag in enumerate(READERS):
                assert d[tag+'_after20'] == group['loss'][ix+(j,)].sum()
        for tag in READERS:
            assert d[tag+'_after20'] == d[tag+'_before20']-d[tag+'_gain20']+d[tag+'_harm20']
        rows[a, p, c, level] = dict(arm=a, panel=p, clock=c, stratum=level, **d)
    for a, p, c in product('RM', 'SA', CLOCKS):
        total = summary[a, p, c, 'all']
        for left, right in [('F', 'D'), ('normal', 'degraded'), ('nominal', 'shifted'),
                            ('as_planned', 'reversed')]:
            for field, value in total.items():
                assert value == summary[a, p, c, left][field]+summary[a, p, c, right][field]
    assert len(rows) == 216
    table('strata.csv', list(rows.values()))


def summarize(group, totals, damage):
    pairs, impacts, independent = [], [], []
    for a, c in product(range(2), range(len(CLOCKS))):
        tag, name = 'RM'[a], CLOCKS[c]
        def count(field, p):
            return group[field][group['keep'], a, p, c].sum(0)
        for p in range(2):
            d = damage[tag, 'SA'[p], name]
            assert d['n'] == (1+2*p)*46080 == sum(d[f'changed{j}'] for j in range(3))
            assert d['pixel_left']+d['pixel_right'] == d['changed1']+2*d['changed2']
            if tag == 'R':
                assert d['pixel_left'] == count('left', p) and d['pixel_right'] == count('right', p)
            impacts.append(dict(arm=tag, panel='SA'[p], clock=name, **d))
        for j, reader in enumerate(READERS):
            for p in (0, 1):
                d = damage[tag, 'SA'[p], name]
                assert sum(d[f'{reader}_changed{z}_20'] for z in range(3)) == count('loss', p)[j]
            left, right = (totals[tag, name, eye, reader] for eye in 'LR')
            for eye, d in [('L', left), ('R', right)]:
                assert d['n'] == 138240
                assert d['s20'] == 3*count('loss', 0)[j] and d['a20'] == count('loss', 1)[j]
                assert d['s20']-d['a20'] == d['improved20']-d['harmed20']
                assert d['previously_same'] == 3*count('twins', 0)
                assert d['now_same'] == count('twins', 1)
                assert d['separated']-d['merged'] == d['previously_same']-d['now_same']
                if reader != 'G':
                    assert sum(d[k] for k in ('both_correct', 'one_wrong', 'both_wrong')) == d['separated']
                pixels = d['s20']-d['observations_A_clock_S20']
                timing = d['observations_A_clock_S20']-d['a20']
                if c < 2:
                    assert d['switches'] == timing == 0
                pairs.append(dict(arm=tag, clock=name, fixed=eye, reader=reader, **d,
                                  pixel_gain20=pixels, timing_gain20=timing,
                                  timing_first20=d['s20']-d['observations_S_clock_A20'],
                                  pixel_last20=d['observations_S_clock_A20']-d['a20']))
            # Equal density on the 16 ordered event pairs = 1/4 S plus 3/4 A.
            independent.append(dict(arm=tag, clock=name, reader=reader, n=184320,
                wrong20=int(count('loss', 0)[j]+count('loss', 1)[j]),
                error_pct=5*(count('loss', 0)[j]+count('loss', 1)[j])/184320,
                twin_pct=200*(count('twins', 0)+count('twins', 1))/184320))
    table('movement.csv', pairs)
    table('pixel_changes.csv', impacts)
    table('independent.csv', independent)


def main(lock):
    bank(lock)
    group = load(HERE/'groups.npz')
    summary = defaultdict(Counter)
    case = np.indices(SHAPE).reshape(7, -1)
    stats, totals, damage = Counter(), defaultdict(Counter), defaultdict(Counter)
    for j, suffix in product(range(10), ['', 'T']):
        raw = [load(HERE/f'{kind}{suffix}_{j:02d}_raw.npz') for kind in 'FD']
        ids = signatures(*raw, stats)
        for kind, samples, book in zip('FD', raw, ids, strict=True):
            out = load(HERE/f'{kind}{suffix}_{j:02d}_out.npz')
            data = roll(samples, out, book, case)
            protection(samples, out, data, case, kind+suffix, summary)
            couple(samples, out, data, case, totals, damage)
        print('DUAL_EXCHANGE', j, suffix or 'normal', flush=True)
    summarize(group, totals, damage)
    strata(group, summary)
    dump(HERE/'signatures.json', dict(lock=lock, checks=dict(stats)))
    print('DUAL_SIGNATURES', dict(stats))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
