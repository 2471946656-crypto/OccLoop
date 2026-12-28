"""Read-only B45.14 paper counts. Requires only NumPy and the public archive.

The slower pixel and path replays are b4514_sensor_check.py and b4514_verify.py.
Here we read saved predictions, never model weights, and never fit or render.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / 'b45' / 'arrow'
MANIFEST = 'bb668b0aee42351bda110ae7e990d8ba6cb3c45844a01d52dff46d5b48273ed7'
LAWS = 'TQRBUXSJL'


def require(value, what):
    if not value:
        raise ValueError(what)


def check_files():
    manifest = (ROOT / 'reproduction.json').read_bytes()
    require(sha256(manifest).hexdigest() == MANIFEST, 'Unexpected reproduction.json')
    files = json.loads(manifest)['sha256']
    require(len(files) == 118, 'Incomplete manifest')
    for path, expected in files.items():
        require(sha256((ROOT / path).read_bytes()).hexdigest() == expected, path)
    print('Matched', len(files), 'file hashes')


def check_law(law, design, ties, methods):
    with np.load(ROOT / (law + '.npz'), allow_pickle=False) as data:
        release = design['test_' + law + '_keep']
        seed = design['test_' + law + '_seed']
        require((release.reshape(32, 20).sum(1) == 18).all(), 'Wrong release count')
        require(np.all(data['keep'] == release[:, None, None]), 'Changed release set')
        require(np.all(data['seed'] == seed[:, None, None]), 'Changed group order')
        y = data['truth'][release]
        a = data['answers'][release]
        tied = ties[law][release]
        possible = (data['cuts'][release] & 3) == 0
        ref = data['true_paths'][release]
        require(np.all(data['available'][release] & ~data['bad_input'][release]), 'Invalid input')
        require(np.all(np.isin(y, [0, 1])) and np.all(np.isin(a, [0, 1])), 'Missing values')
        require(np.all(np.isin(tied, [0, 1])), 'Missing tie predictions')
        require(y.shape == (576, 3, 2 if law in 'TQ' else 1), 'Wrong denominator')
        if law in 'TQ':
            require(np.all(y.sum(-1) == 1), 'Pair does not have opposite exits')
            require(np.array_equal(a[:, 0, 0], a[:, 0, 1]), 'Centered predictions differ')
        # Even paths are original order, odd paths are swapped. Collapse 24 to two.
        exits = possible.reshape(*y.shape, 12, 2).any(-2)
        mask = exits[..., 0].astype(int) + 2 * exits[..., 1]
        require(np.array_equal(data['mask'][release], mask), 'Inconsistent candidate mask')
        lost = (mask & (1 << y)) == 0
        require(not lost.any() and not (ref & ~possible).any(), 'False exclusion')
        require(np.all(ref.any(-1)), 'Missing reference paths')
        safety = np.array([y.size, (mask == 1 + y).sum(), (mask == 3).sum(), ref.sum()])
        errors = {name: a[:, 1, :, col] != y[:, 1] for col, name in enumerate(methods)}
        for arm, name in [(0, 'flat'), (2, 'offset')]:
            errors[name] = a[:, arm, :, methods.index('learned')] != y[:, arm]
        for j, name in enumerate(['fitted_dp', 'classic_vote', 'fitted_vote']):
            errors[name] = tied[:, :, j - 3] != y[:, 1]
        first = a[:, 1, :, methods.index('classical_direction')]
        require(np.array_equal(first, a[:, 1, :, methods.index('shared_direction')]),
                'Registered DP choices differ')
        require(np.array_equal(first, tied[..., 0]), 'Tie order changed')
        return errors, safety


def main():
    check_files()
    meta = json.loads((ROOT / 'results.json').read_bytes())
    require(meta['arms'] == ['flat', 'ramp', 'offset'], 'Unexpected arm order')
    errs = {}
    total = np.zeros(4, dtype=int)
    with np.load(ROOT / 'design.npz') as design, np.load(ROOT / 'tied_answers.npz') as ties:
        ids = np.concatenate([design[k] for k in design if k.endswith('_seed')])
        require(len(np.unique(ids)) == len(ids) == 8160, 'Overlapping sample IDs')
        for law in LAWS:
            errs[law], counts = check_law(law, design, ties, meta['methods'])
            total += counts
    print('Errors by configuration, ramp except flat and offset')
    print(f'{"configuration":22s}', *(f'{law:>5}' for law in LAWS), '    TQ')
    for name in errs['T']:
        values = [int(errs[law][name].sum()) for law in LAWS]
        print(f'{name:22s}', *(f'{v:5d}' for v in values), f'{sum(values[:2]):6d}')
    print('TQ paired changes, single decisions and independent groups')
    for before, after in [('classical_direction', 'learned'), ('classical_direction', 'fitted_dp'),
                          ('fitted_dp', 'learned'), ('offset', 'learned'), ('skip_meter', 'learned')]:
        diff = np.concatenate([errs[k][before].astype(int) - errs[k][after] for k in 'TQ'])
        delta = diff.sum(1)
        print(before, '->', after, 'corrected', (diff > 0).sum(), 'added', (diff < 0).sum(),
              'groups better', (delta > 0).sum(), 'worse', (delta < 0).sum())
    print('Checked, unique correct, ambiguous, retained references:', *total)
    print('No exclusions. Upper bound per family: %.6f%%' % (100 * (1 - (.05 / 9)**(1 / 576))))


if __name__ == '__main__':
    main()
