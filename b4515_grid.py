"""Fresh paired calibration-error challenges, B45.15a. No development split."""
from pathlib import Path
import json
import numpy as np

from b4513_grid import digest, npz, save, TIMES

ROOT = Path('b45/polarity')
PREVIOUS = Path('b45/arrow')
LAWS = 'TQRJL'
N = 640
SHARD = 80
SINGLE = (1, 2, 4, 8)
FROZEN = {
    'model.json': '3caa14bf2c986bfade0ffffd659ad466633853720232b6f90b13890d8b89307d',
    'ties.json': '5c14b3b539fb1e90c644a7820123de19d6723e9c8b56bb24d2098fabdc4c90fb',
    'design.npz': '48c732b8072b8db04312b23c90e0859688472a32791d31c56717c80653bac8b5',
}


def models():
    for name, signature in FROZEN.items():
        if digest(PREVIOUS / name) != signature:
            raise ValueError('Unexpected B45.14 input: ' + name)
    return tuple(json.loads((PREVIOUS / key).read_bytes()) for key in ('model.json', 'ties.json'))


def masks(law):
    return np.arange(16) if law in 'TQ' else np.array((0, *SINGLE))


def bits(pattern):
    """[mask, window] with 1 indicating executed time weights were reversed."""
    return np.column_stack([np.zeros((len(pattern), 5), bool),
                            (pattern[:, None] & np.asarray(SINGLE)) > 0])


def bank(law, index):
    return ROOT / 'bank' / f'{law}_{index:02d}.npz'


def design():
    models()
    with np.load(PREVIOUS / 'design.npz') as base:
        result = dict(hom=base['hom'], time=TIMES, mass=base['mass'][1], taps=base['taps'])
    for i, law in enumerate(LAWS):
        seeds, slots, keep = [], [], []
        for block in range(N // 20):
            def perm(code):
                return np.random.default_rng([451500 + code, i, block]).permutation(20)
            seeds.extend(1451500000 + i * 100000 + block * 100 + perm(1))
            slots.extend(perm(2) % 4)
            keep.extend(perm(3) < 18)
        result[law + '_seed'] = np.asarray(seeds)
        result[law + '_slot'] = np.full(N, -1) if law in 'TQ' else np.asarray(slots)
        result[law + '_keep'] = np.asarray(keep)
        result[law + '_patterns'] = masks(law)
    numbers = np.concatenate([result[k + '_seed'] for k in LAWS])
    if len(np.unique(numbers)) != N * len(LAWS):
        raise ValueError('Group IDs must be unique')
    for old in (PREVIOUS, Path('b45/turns'), Path('b45/turns/guard')):
        with np.load(old / 'design.npz') as f:
            past = np.concatenate([f[k] for k in f if k.endswith('_seed')])
            if np.intersect1d(numbers, past).size:
                raise ValueError('Overlapping groups')
    return result


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True)
    npz(ROOT / 'design.npz', **design())
    print('Independent carriers', len(LAWS) * N, 'released', len(LAWS) * N * 9 // 10)
