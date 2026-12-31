"""Descriptive B45.19a diagnostics after scoring. No model or threshold changes.

1. Count errors made on BOTH schedules by the same readout.
2. Isolate a change in the sixth exposure, matching the other eight pairs.
"""
import argparse
import csv
from itertools import product
import numpy as np
from b4518_core import same, dump, load, save
from b4518d_score import group_sum, symbols
from b4519_design import HERE, LAWS, paths, verify
from b4519_score import CASE, PANEL, table
from b4519_template import template
from b4519_witness import true_link, chronological

I, R, MODE, ARM, L, RIGHT, WORLD = CASE
ROW = np.arange(len(I))
NETS = ('H', 'K', 'J', 'T2', 'E', 'E6')


def outcome(raw, out, j, law, main, extra):
    truth = true_link(raw, out, ROW)
    start = out['prefix'][I, R, 4]
    end = out['tail'][out['lookup'][0, :, -1]]
    act = out['choice'][:, -1]
    forced = out['policies'][:, :, 4]
    same(forced[:, :, 0], forced[:, :, 1])
    wrong = forced[:, :, 0] != truth[:, None]
    high = np.abs(out['margins'][:, :, 2]) >= np.log(19.)
    both = wrong.all(1)
    early, late = wrong.T
    high_miss = high & wrong
    now, other = wrong[ROW, act], wrong[ROW, 1-act]
    v = dict(n=np.ones(len(I), 'i1'), wrong_b=early, wrong_d=late,
             only_wrong_b=early & ~late, only_wrong_d=~early & late, both_wrong=both,
             both_right=~(early | late), wrong_I=now, lost=now & ~other, saved=~now & other,
             both_high_wrong=high_miss.all(1), high_wrong_I=high_miss[ROW, act],
             best_cost=(wrong.astype(int)+high_miss).min(1))
    data = {k:group_sum(a, CASE) for k, a in v.items()}
    part = slice(j*40, j*40+40)
    ix = part, LAWS.index(law)
    loss = main['loss'][ix]
    for k, name in [(0, 'wrong_b'), (1, 'wrong_d'), (-1, 'wrong_I')]:
        same(data[name]*20, loss[..., k, 4])
    same(data['high_wrong_I'], main['high_wrong'][ix][..., -1])
    same(data['wrong_I'], data['both_wrong']+data['lost'])
    same(data['both_wrong']+data['both_right']+data['only_wrong_b']+data['only_wrong_d'], data['n'])
    same(data['best_cost'], data['both_wrong']+data['both_high_wrong'])
    if law.startswith('F'):
        return data, None
    # Do not force a fixed action on the model. Require it to have chosen d.
    assert act.all()
    eyes = out['each'][out['lookup'][1, :, :3]]
    e6 = template(out['state'][I, R, 2], start, end, eyes, True, out['mask'][:, 1])[1]
    wrong6 = e6 != truth
    same(group_sum(wrong6, CASE), extra[ix][..., -1])
    selection = out['policies'][:, 1, :, 0][:, [2, 3, 4, 6, 7]]
    mistakes = np.column_stack([selection != truth[:, None], wrong6])
    same(mistakes[:, 2], now)
    for k, who in enumerate((2, 3, 4, 6, 7)):
        same(20*group_sum(mistakes[:, k], CASE), loss[..., -1, who])
    return data, (raw, out, truth, mistakes, high[:, 1])


def example(d, c, row, j, suffix):
    result = dict(shard=j, row=int(row), seed=int(d[0]['seed'][I[row]]),
                  rig=int(R[row]), inversion_mode=int(MODE[row]), left='abde'[L[row]],
                  right='abde'[RIGHT[row]], world=int(WORLD[row]), arm='Y', clock='034')
    assert ARM[row] == 1
    for (raw, out, truth, error, _), tag in zip((d, c), 'DC', strict=True):
        packet, guess, score = chronological(raw, out, row)
        assert int(truth[row] != guess) == error[row, 2]
        dest = HERE/('shift_'+tag+'.npz')
        if not dest.exists():
            save(dest, **packet)
        check = load(dest)
        assert set(packet) == set(check)
        for key in packet:
            same(packet[key], check[key])
        if tag == 'D':
            first = packet
        else:
            for key in packet:
                if key == 'gray':
                    change = (first[key] != packet[key]).sum((1, 2, 3))
                    same(np.flatnonzero(change), [5])
                    result['changed_pixels_in_pair_six'] = int(change[5])
                else:
                    same(first[key], packet[key])
        result[tag] = dict(law=tag+suffix, truth=int(truth[row]), J=int(guess),
                           J_preference=score, errors={k:bool(v) for k, v in
                           zip(NETS, error[row], strict=True)})
    dump(HERE/'shift_example.json', result)


def match(d, c, j, suffix, found):
    for key in ['white', 'entry', 'seed', 'keep', 'flip', 'hom', 'width', 'polarity',
                'offset', 'jitter', 'beta', 'parameters']:
        same(d[0][key], c[0][key])
    same(d[2], c[2])
    same(d[1]['choice'][:, -1], c[1]['choice'][:, -1])
    both = {k:np.concatenate([x[0][k] for x in [d, c]]) for k in ['index', 'pixels', 'counts']}
    letters = np.split(symbols(both), [len(d[0]['counts'])])
    def bank(label, out):
        ids = out['key'][out['lookup'][1]]
        return label[ids, np.arange(2)]
    diff = (bank(letters[0], d[1]) != bank(letters[1], c[1])).any(2)
    same(diff[:, 0], np.ones(len(I), bool))
    assert not diff[:, 1:].any()
    # J, H, K and the template readers ignore the returned bit.
    missed, hit = d[3], c[3]
    entered = ~missed & hit
    high_old = missed[:, 2] & d[4]
    high_new = hit[:, 2] & c[4]
    info = dict(n=np.ones(len(I), 'i1'), D=missed, C=hit, broke=entered, rescued=missed & ~hit,
                persistent=missed & hit, D_high_error=high_old, C_high_error=high_new,
                enter_high_error=~high_old & high_new, leave_high_error=high_old & ~high_new,
                correct_to_high_error=~missed[:, 2] & high_new,
                changed_query=d[1]['address'][:, 1] != c[1]['address'][:, 1],
                changed_mask=d[1]['mask'][:, 1] != c[1]['mask'][:, 1])
    include = d[0]['keep'][I] & (ARM == 1) & info['correct_to_high_error']
    if not found and include.any():
        example(d, c, np.flatnonzero(include)[0], j, suffix)
        found = True
    return {k:group_sum(v, CASE) for k, v in info.items()}, found


def summarize(outcomes, shifts, keep):
    rows, pairs = [], []
    for a, panel in product(range(2), PANEL):
        for z in range(2):
            def count(v):
                return int(sum(v[keep, t, a, p].sum() for p in PANEL[panel] for t in (0, 1+z, 3, 4+z)))
            r = {k:count(v) for k, v in outcomes.items()}
            same(r['wrong_I']-r['lost'], r['both_wrong'])
            rows.append(dict(trial='DC'[z]+'XY'[a], panel=panel, **r))
        for n, head in enumerate(NETS):
            values = {}
            for name, block in shifts.items():
                if block.ndim == 5:
                    data = block[..., n]
                elif name in ('n', 'changed_query', 'changed_mask') or head == 'J':
                    data = block
                else:
                    values[name] = ''
                    continue
                values[name] = int(sum(data[keep, :, a, p].sum() for p in PANEL[panel]))
            assert values['broke']-values['rescued'] == values['C']-values['D']
            assert values['persistent']+values['rescued'] == values['D']
            pairs.append(dict(arm='XY'[a], panel=panel, reader=head, **values))
    return rows, pairs


def validate(data, outcomes, shifts):
    # Check that the changes in the late branch explain the ENTIRE
    # corresponding change in the two released trials.
    with (HERE/'limits.csv').open('r', encoding='utf-8', newline='') as f:
        lower = {row['trial']:row for row in csv.DictReader(f) if row['clock'] == 'I'}
    with (HERE/'template.csv').open('r', encoding='utf-8', newline='') as f:
        templ = {(row['trial'], row['panel']):row for row in csv.DictReader(f) if row['clock'] == 'I'}
    with (HERE/'results.csv').open('r', encoding='utf-8', newline='') as f:
        main = {(row['trial'], row['panel'], row['reader']):row
                for row in csv.DictReader(f) if row['clock'] == 'I'}
    for row in outcomes:
        trial = row['trial']
        same(row['wrong_I'], int(templ[(trial, row['panel'])]['J']))
        if row['panel'] == 'All':
            b = lower[trial]
            for field, metric in [('both_wrong', 'wrong'), ('best_cost', 'cost'),
                                  ('both_high_wrong', 'high_wrong')]:
                assert row[field] <= int(b['known_branch_floor_'+metric]) <= int(b['prefix_floor_'+metric])
    for hit in shifts:
        arm, p, h = hit['arm'], hit['panel'], hit['reader']
        def read(t):
            if h == 'E6':
                return int(templ[t+arm, p][h])
            return int(main[t+arm, p, h]['expected20'])//20
        same(read('C')-read('D'), hit['broke']-hit['rescued'])
        if h == 'J':
            errors = {r['trial'][0]:r['high_wrong_I'] for r in outcomes
                      if r['trial'][1] == arm and r['panel'] == p}
            same(errors['C']-errors['D'], hit['C_high_error']-hit['D_high_error'])
    assert sum(r['n'] for r in shifts if r['reader'] == 'J' and r['panel'] == 'All') == 512*int(data['keep'].sum())


def main(lock):
    verify(lock)
    main_data = load(HERE/'groups.npz')
    e6 = load(HERE/'template_groups.npz')['E6']
    found = False
    all_groups, changes = [], []
    for j in range(5):
        tab, cross = [], []
        for suffix in ('', 'T'):
            late = []
            for name in 'FDC':
                law = name+suffix
                raw, out = map(load, paths(law, j))
                entry, pair = outcome(raw, out, j, law, main_data, e6)
                tab.append(entry)
                if pair is not None:
                    late.append(pair)
            terms, found = match(*late, j, suffix, found)
            cross.append(terms)
        all_groups.append({k:np.stack([v[k] for v in tab], 1) for k in tab[0]})
        changes.append({k:np.stack([v[k] for v in cross], 1) for k in cross[0]})
    outcomes = {k:np.concatenate([v[k] for v in all_groups]) for k in all_groups[0]}
    shifts = {k:np.concatenate([v[k] for v in changes]) for k in changes[0]}
    rows, pairs = summarize(outcomes, shifts, main_data['keep'])
    validate(main_data, rows, pairs)
    joined = dict(seed=main_data['seed'], keep=main_data['keep'],
                  **{'outcome_'+k:v for k, v in outcomes.items()},
                  **{'shift_'+k:v for k, v in shifts.items()})
    path = HERE/'decomposition.npz'
    if not path.exists():
        save(path, **joined)
    check = load(path)
    assert set(check) == set(joined)
    for k, v in check.items():
        same(v, joined[k])
    table('actions.csv', rows)
    table('shift.csv', pairs)
    dump(HERE/'decomposition.json', dict(lock=lock, readers=NETS, verified_pairs=int(shifts['n'].sum()),
                                        released_pairs=int(shifts['n'][main_data['keep']].sum()),
                                        witness=found))
    print('RISK_MATCHED', int(shifts['n'].sum()), 'example', found)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
