"""B45.15d post-score accounting only. No model, threshold or test selection."""
from hashlib import sha256
from io import StringIO
from pathlib import Path
import csv
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent / 'b45' / 'gain'
SOURCE = '9c2ced95de5fa7fd27a41b6c5c88fd2909a6cc47b4aa162b509ab088aa07dbb7'
HEADS = ('gate', 'static', 'branches', 'constant')
CHANCE = np.array([.95, .05])


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-12, atol=2e-11)


def read(path, digest):
    assert sha256(path.read_bytes()).hexdigest() == digest
    return json.loads(path.read_bytes())


def decompose(prob, event):
    """Orthogonal components of expected Brier score. Last two event axes: reply, class."""
    switch = prob[..., 0]+prob[..., 1]
    gain = prob[..., 0]-prob[..., 1]
    count = 1.-event[..., 2]
    signed = event[..., 0]-event[..., 1]
    a = 1.5*(switch[..., None]-count[..., None, :])**2
    b = .5*(gain[..., None]-signed[..., None, :])**2
    direct = ((prob[..., None, :]-event[..., None, :, :])**2).sum(-1)
    close(a+b, direct)
    return np.stack([a @ CHANCE, b @ CHANCE], axis=-1)


def pair_anchor(prob, adopt, event, wrong, reply, truth):
    """T/Q with exactly two reversals. Compare world zero with its complementary mask."""
    assert adopt.shape == reply.shape == truth.shape == wrong.shape[:-1] == prob.shape[:-2]
    assert adopt.shape[1:] == (6, 2)
    def split(x):
        return x[:, :, 0], x[:, ::-1, 1]

    for x in [adopt, prob, wrong]:
        a, b = split(x)
        np.testing.assert_array_equal(a, b)
    for x in [reply, truth]:
        a, b = split(x)
        assert np.isin(x, (0, 1)).all() and (a != b).all()
    assert (wrong.sum(-1) == 1).all()
    a, b = split(event)
    target = np.einsum('...rc,r->...c', (a+b)/2, CHANCE)
    good = ~wrong[:, :, 0, 0]
    yes = adopt[:, :, 0]
    close(target[..., 0], np.where(good, .475, .025))
    close(target[..., 1], np.where(good, .025, .475))
    close(target[..., 2], .5)
    floor = 1.-(target**2).sum(-1)
    close(floor, .52375)
    distance = ((prob[:, :, 0] - target[..., None, :])**2).sum(-1)
    # 'good' is an oracle descriptor, never exposed before scoring.
    counts = {tag: int(v.sum()) for tag, v in (
        ('accept_good', yes & good), ('reject_good', ~yes & good),
        ('accept_bad', yes & ~good), ('reject_bad', ~yes & ~good))}
    assert sum(counts.values()) == yes.size
    rate = .05 + .45*(int((~yes).sum()) + 2*counts['accept_bad'])/yes.size
    return dict(pairs=int(yes.size), **counts, best_possible_error=.05,
                gate_error=rate, brier_floor=.52375,
                excess={k: float(distance[..., j].mean()) for j,k in enumerate(HEADS)})


def summary(data, table):
    w, loss, forecast, event, allow = [data[k] for k in ('weight','loss','forecast','event','admit')]
    assert int(w.sum()) == table['mass']
    def total(x):
        return np.tensordot(w, x, axes=1)
    out = {}
    for j, k in enumerate(HEADS):
        a, b = total(loss[:, j])/w.sum()
        close(a+b, table['forecasts'][k]['brier'])
        out[k] = dict(switch=float(a), signed=float(b), total=float(a+b))

    def rates(mask):
        part = w*mask
        n = int(part.sum())
        if not n:
            return dict(mass=0)
        actual = part @ event[:, :2]
        predicted = part @ forecast[:, 0, :2]
        return dict(mass=n, predicted=predicted.tolist(), actual=actual.tolist(),
                    rate_percent=(100*actual/n).tolist(),
                    predicted_percent=(100*predicted/n).tolist())

    gate, static = allow[:, 0], allow[:, 1]
    active = rates(gate)
    close(active['mass'], table['admitted']['gate'])
    if active['mass']:
        close(active['actual'], np.array(table['selected'][:2])*w.sum())
        close(active['predicted'], np.array(table['predicted_selected'][:2])*w.sum())
    # Gain of using the full model instead of the static model.
    only_gate = rates(gate & ~static)
    only_static = rates(~gate & static)
    def net(row):
        c, h = row.get('actual', [0., 0.])
        return c-h
    delta = net(only_gate)-net(only_static)
    err = table['methods']
    close(20*delta, err['static']['units20']-err['gate']['units20'])
    return dict(parts=out, gate=active, only_gate=only_gate, only_static=only_static,
                gate_vs_static_points=100*delta/int(w.sum()))


def inspect_branches(wrong, use, signs, reply, is_clean):
    """Factor precommitted decisions by reply and eligibility, with no new policy."""
    rows = {}
    passive = wrong('ignore')
    assert np.array_equal(passive[..., 0], passive[..., 1])
    anchor, direct = wrong('anchor'), wrong('direct')
    same = np.ptp(np.sign(signs), axis=-1) == 0
    responsive = use[..., 3]
    gate = use[..., 0]
    assert not (gate & ~responsive).any()
    assert np.array_equal(responsive, anchor[..., 0] != anchor[..., 1])
    np.testing.assert_array_equal(wrong('gate'), np.where(gate[..., None], anchor, passive))
    if is_clean:
        assert not reply.any()
        # If the queried exposure executed as commanded and the reply is true,
        # correcting only that measurement must leave the original path cost intact.
        np.testing.assert_array_equal(direct[..., 0], passive[..., 0])
    for tag, subset in [('ineligible', ~responsive), ('declined', responsive & ~gate), ('accepted', gate)]:
        base = passive[subset]
        chosen = anchor[subset]
        corrected = (base & ~chosen).sum(0)
        harmed = (~base & chosen).sum(0)
        count = int(subset.sum())
        np.testing.assert_array_equal(corrected-harmed, base.sum(0)-chosen.sum(0))
        if tag == 'ineligible':
            np.testing.assert_array_equal(chosen[:, 0], chosen[:, 1])
        rows[tag] = dict(n=count, unanimous=int(same[subset].sum()), passive_errors=int(base[:, 0].sum()),
                         direct_errors=direct[subset].sum(0).tolist(), anchor_errors=chosen.sum(0).tolist(),
                         anchor_fix=corrected.tolist(), anchor_harm=harmed.tolist())
    assert sum(x['n'] for x in rows.values()) == gate.size
    return rows


def rows(score, law, manifest, grid):
    path = ROOT/'test'
    a, b = path/f'{law}_potential.npz', path/f'{law}_labels.npz'
    assert sha256(a.read_bytes()).hexdigest() == manifest['sha256']['test/'+a.name]
    assert sha256(b.read_bytes()).hexdigest() == score['labels'][b.name]
    with np.load(a) as x, np.load(b) as y:
        keep = y['keep']
        np.testing.assert_array_equal(keep, grid['test_'+law+'_keep'])
        assert int(keep.sum()) == 576
        truth, reply, chosen = (y[k][keep] for k in ('truth', 'reply', 'decisions'))
        admit, forecast = x['admit'][keep], x['forecast'][keep]
        rates = x['reading'][keep, ..., 5:, 8]
    names = score['methods']
    def wrong(k):
        return chosen[..., names.index(k), :] != truth[..., None]
    orig, changed = wrong('ignore'), wrong('responsive')
    event = np.stack([orig & ~changed, ~orig & changed, orig == changed], axis=-1).astype(float)
    loss = decompose(forecast, event)
    target = np.einsum('...rc,r->...c', event, CHANCE)
    patterns = grid['test_'+law+'_patterns']
    flips = np.array([int(m).bit_count() for m in patterns])
    out, pairs = {}, None
    for n in np.unique(flips):
        select = flips == n
        def flat(v):
            return v[:, select].reshape(-1, *v.shape[3:])
        data = dict(forecast=flat(forecast), event=flat(target), loss=flat(loss), admit=flat(admit),
                    weight=np.ones(flat(admit).shape[0], dtype=np.int64))
        ref = score['scores'][law]['release']['flips'][str(n)]
        out[law+str(n)] = summary(data, ref)
        out[law+str(n)]['branches'] = inspect_branches(
            lambda k: flat(wrong(k)), data['admit'], flat(rates), flat(reply), n == 0)
        if n == 2:
            assert law in 'TQ' and (patterns[select]+patterns[select][::-1] == 15).all()
            assert admit[..., 3][:, select].all()
            np.testing.assert_array_equal(changed[:, select], wrong('anchor')[:, select])
            pairs = pair_anchor(forecast[:, select], admit[..., 0][:, select], event[:, select],
                                changed[:, select], reply[:, select], truth[:, select])
            for name in HEADS:
                close(.52375+pairs['excess'][name], ref['forecasts'][name]['brier'])
            close(pairs['gate_error']*100, ref['methods']['gate']['percent'][2])

    weight = np.broadcast_to(np.array(([12,3,2,0,0] if law in 'TQ' else [36,9]))[flips][None, :, None],
                             truth.shape)
    assert (weight.sum((1, 2)) == 72).all()
    points20 = (wrong('static').astype(int) - wrong('gate').astype(int)) @ [19, 1]
    group = (weight*points20).sum((1, 2))
    def vector(v):
        return v.reshape(-1, *v.shape[3:])
    values = dict(forecast=vector(forecast), event=vector(target), loss=vector(loss),
                  admit=vector(admit), weight=vector(weight))
    return values, group, out, pairs


def printable(score):
    out = StringIO()
    w = csv.writer(out, lineterminator='\n')
    w.writerow(['law','reversals','list','groups','packets','policy','adopted','wrong_honest',
                'wrong_inverted','wrong_q5','fix_vs_ignore_q5','harm_vs_ignore_q5',
                *(f'error_percent_q{q}' for q in score['q_percent'])])
    for law, db in score['scores'].items():
        for name in ('all','release'):
            for k, table in db[name]['flips'].items():
                for method, v in table['methods'].items():
                    w.writerow([law, k, name, table['groups'], table['mass'], method,
                                table['admitted'].get(method, ''), v['honest'], v['inverted'],
                                *(f'{v[t]/20:.2f}' for t in ('units20','corrected20','added20')),
                                *(f'{pct:.8f}' for pct in v['percent'])])
    assert len(out.getvalue().splitlines()) == 641
    return out.getvalue()


def diagnose(score):
    manifest = read(ROOT/'test'/'bound.json', score['bound'])
    assert sha256((ROOT/'design.npz').read_bytes()).hexdigest() == manifest['sha256']['design.npz']
    held, by_count, pairs, groups = {}, {}, {}, {}
    with np.load(ROOT/'design.npz') as f:
        for law in 'TQRJL':
            held[law], groups[law], partial, pair = rows(score, law, manifest, f)
            by_count.update(partial)
            if pair:
                pairs[law] = pair
    def join(keys):
        return {k: np.concatenate([held[law][k] for law in keys]) for k in held['T']}
    main = summary(join('QL'), score['primary'])
    secondary = summary(join('TRJ'), score['secondary'])
    values = np.concatenate([groups[law] for law in 'QL'])
    cmp = score['contrasts']['static']
    group_summary = {}
    for tag, take in [('wins', values > 0), ('losses', values < 0), ('ties', values == 0)]:
        assert int(take.sum()) == cmp[tag]
        group_summary[tag] = dict(groups=int(take.sum()), mean_gain_points=float(5*values[take].mean()/72),
                                  overall_points=float(5*values[take].sum()/(72*len(values))))
    close(cmp['gain_points'], sum(t['overall_points'] for t in group_summary.values()))
    close(cmp['gain_points'], main['gate_vs_static_points'])
    return dict(score=SOURCE, primary=main, secondary=secondary, gate_vs_static=group_summary,
                mirror_pairs=pairs, by_count=by_count)


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key, v in a.items():
            compare(v, b[key])
    elif isinstance(a, (float, list)):
        close(a, b)
    else:
        assert a == b


def main():
    if not __debug__ or sys.argv[1:] not in ([], ['--write']):
        raise RuntimeError('Run with assertions and no arguments to verify, or --write to export')
    score = read(ROOT/'results.json', SOURCE)
    output, table = diagnose(score), printable(score)
    p, t = ROOT/'decomposition.json', ROOT/'errors.csv'
    if sys.argv[1:]:
        p.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
        t.write_text(table, encoding='utf-8', newline='\n')
    compare(output, json.loads(p.read_bytes()))
    assert table == t.read_text(encoding='utf-8')
    for key, v in output['primary']['parts'].items():
        print(key, v)
    print('Full vs static:', output['gate_vs_static'])
    for key, v in output['mirror_pairs'].items():
        print(key, v)
    print('Verified post-score decomposition and 640 CSV rows')


if __name__ == '__main__':
    main()
