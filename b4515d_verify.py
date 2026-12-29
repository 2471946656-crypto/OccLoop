"""Independent camera and DP replay using the earlier B45.15c audit."""
from collections import Counter
from pathlib import Path
import sys
import json
import numpy as np
from b4514_verify import file_hash
from b4515_images import reconstruct, check_pair
from b4515c_verify import check_block

ROOT = Path('b45/gain')
OLD = Path('b45/arrow')


def check(part, task):
    base = ROOT / part
    index = json.loads((base/'bound.json').read_bytes())
    for p, h in index['sha256'].items():
        assert file_hash(ROOT/p) == h
    for p, h in index['source'].items():
        assert file_hash(OLD/p) == h
    model, ties = [json.loads((OLD/p).read_bytes()) for p in ('model.json', 'ties.json')]
    with np.load(ROOT/'design.npz') as f:
        grid = dict(f)
    stats = Counter()
    for law in ('TRJ' if part == 'fit' else 'TQRJL'):
        prefix = f'{part}_{law}_'
        patterns = list(range(16)) if law in 'TQ' else [0,1,2,4,8]
        np.testing.assert_array_equal(grid[prefix+'patterns'], patterns)
        if task == 'decisions':
            with np.load(base/f'{law}_potential.npz') as x, np.load(base/f'{law}_labels.npz') as y:
                d = {**dict(x), **dict(y)}
            for k in ('seed', 'keep'):
                np.testing.assert_array_equal(d[k], grid[prefix+k])
        for j in range(len(grid[prefix+'seed'])//80):
            sl = slice(80*j, 80*j+80)
            with np.load(base/'bank'/f'{law}_{j:02d}.npz') as f:
                raw = dict(f)
            for k in ('seed', 'keep', 'slot'):
                np.testing.assert_array_equal(raw[k], grid[prefix+k][sl])
            if task == 'images':
                for image in reconstruct(raw, law):
                    stats['images'] += image.size//19200
                    stats['gray'] += image.size
                    if law in 'TQ':
                        radius, pairs = check_pair(image)
                        assert radius == 2 and pairs == 16
                        stats['pairs'] += pairs
            else:
                for t in range(0, 80, 20):
                    sub = slice(t, t+20)
                    take = slice(80*j+t, 80*j+t+20)
                    a = int(raw['counts'][:t].sum())
                    b = a + int(raw['counts'][sub].sum())
                    one = {k: v[a:b] if k in ('index', 'pixels') else v[sub] for k, v in raw.items()}
                    check_block({k: v[take] for k, v in d.items()}, one, patterns, model, ties, stats)
        print(part, law, stats['images'] if task == 'images' else stats['packets'], flush=True)
    return dict(bound=file_hash(base/'bound.json'), counts=dict(stats), differences=0)


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in (['images'], ['decisions']):
        raise RuntimeError('Use images or decisions with assertions')
    job = sys.argv[1]
    result = {s: check(s, job) for s in ['fit','test']}
    (ROOT / (job+'.json')).write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8', newline='\n')
