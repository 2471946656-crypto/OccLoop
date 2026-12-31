"""Post-design descriptive accounting for B45.18. No policy selection or new tests.

Are the neural and simpler clocks actually doing different things? Count changed
timings and H's bit flips. For a binary outcome with the same truth, every
changed prediction either fixes or spoils one identity. Recover both counts
from the number of flips and the published, paired error difference.
"""
import argparse
from collections import Counter
import csv
import io
from itertools import product
import json
from pathlib import Path
from hashlib import sha256
import numpy as np


HERE = Path(__file__).resolve().parent/'b45'/'timing'/'repair'
CLOCKS = ['014', '034', 'C', 'Phase', 'Memory', 'Rule', 'U', 'V']


def verified(file, h):
    assert sha256(file.read_bytes()).hexdigest() == h


def main(write=False):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    summary = json.loads((HERE/'summary.json').read_bytes())
    verified(HERE/'groups.npz', summary['sha256']['groups.npz'])
    verified(HERE/'bound.json', summary['lock'])
    ledger = json.loads((HERE/'bound.json').read_bytes())
    with np.load(HERE/'groups.npz', allow_pickle=False) as f:
        values = dict(f)
    assert values['keep'].sum() == 360
    totals = {(arm, panel, clock):Counter() for arm, panel, clock in
              product('RM', 'NQ', ['C', 'Phase', 'Memory', 'Rule', 'V'])}
    for law, j, panel in product(('F', 'D', 'FT', 'DT'), range(10), 'NQ'):
        name = HERE/f'{law}_{j:02d}_{panel}_out.npz'
        verified(name, ledger['b45/timing/repair/'+name.name])
        keep = values['keep'][40*j:40*j+40]
        assert keep.sum() == 36
        with np.load(name, allow_pickle=False) as f:
            clock = np.concatenate([f['choice'][keep], f['extra'][keep]], axis=-1)
            answers = f['policies'][keep, ..., 4, :]
            assert np.array_equal(answers[..., 0], answers[..., 1])
            assert np.isin(answers, [0, 1]).all()
            changed_H = answers[..., 0, 0] != answers[..., 1, 0]
            fallback = f['fallback'][keep]
        for a, arm in enumerate('RM'):
            events = slice(4*a, 4*a+4)
            timing = clock[:, :, :, events]
            u = timing[..., 6].astype(bool)
            pivot = 3*int(law.startswith('D'))
            for ref in ['C', 'Phase', 'Memory', 'Rule', 'V']:
                rec = totals[arm, panel, ref]
                other = timing[..., CLOCKS.index(ref)].astype(bool)
                changed = u != other
                # Shape is (group, rig, execution, corruption position, world).
                answer = changed & changed_H[:, :, :, events]
                right = u[:, :, :, pivot, :] == int(pivot == 3)
                active = changed[:, :, :, pivot, :]
                assert np.array_equal(active[..., 0], active[..., 1])
                assert np.array_equal(right[..., 0], right[..., 1])
                rec.update(n=int(u.size), different=int(changed.sum()),
                           U_earlier=int((changed & ~u).sum()), U_later=int((changed & u).sum()),
                           fallback_if_different=int((changed & fallback[:, :, :, events]).sum()),
                           pivotal_twins_avoided=int((active & right)[..., 0].sum()),
                           pivotal_twins_added=int((active & ~right)[..., 0].sum()),
                           H_changed=int(answer.sum()),
                           H_changed_pivotal=int(answer[:, :, :, pivot].sum()))
    rows = []
    for (arm, panel, ref), count in totals.items():
        key = 'RM'.index(arm), 'NQ'.index(panel), values['keep']
        alt, u = [key+(CLOCKS.index(k),) for k in [ref, 'U']]
        assert count['n'] == 46080
        assert count['different'] == count['U_earlier']+count['U_later']
        assert count['U_later']-count['U_earlier'] == int((values['late'][u]-values['late'][alt]).sum())
        if ref == 'Memory':
            assert count['different'] == int(values['overrides'][u].sum())
            assert count['fallback_if_different'] == 0
        dt = count['pivotal_twins_avoided']-count['pivotal_twins_added']
        assert dt == int((values['twins'][alt]-values['twins'][u]).sum())
        bits = count['H_changed']
        diff = int((values['loss'][alt+(4,)]-values['loss'][u+(4,)]).sum())
        assert diff % 20 == 0 and abs(diff) <= bits*20 and (bits+diff//20) % 2 == 0
        fixed = (bits+diff//20)//2
        rows.append(dict(arm=arm, panel=panel, reference=ref, **count, H_fixed=fixed,
                         H_spoiled=bits-fixed, H_net=diff//20))
    report = io.StringIO()
    writer = csv.DictWriter(report, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    dest = HERE/'overlap.csv'
    blob = report.getvalue().encode('utf8')
    if write and not dest.exists():
        with dest.open('xb') as f:
            f.write(blob)
    assert dest.read_bytes() == blob
    print('REPAIR_OVERLAP', len(rows), 'descriptive comparisons')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write', action='store_true', help='Create the missing descriptive table')
    main(p.parse_args().write)
