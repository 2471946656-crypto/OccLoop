"""Full independent image, shutter and DP replay of the frozen B45.15f camera bank."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
from b4514_verify import file_hash
from b4515_images import reconstruct, check_pair
from b4515c_verify import check_block

ROOT = Path('b45/speed')
SOURCE = Path('b45/arrow')


def replay():
    lock = json.loads((ROOT/'bound.json').read_bytes())
    results = json.loads((ROOT/'results.json').read_bytes())
    assert file_hash(ROOT/'bound.json') == results['bound']
    for prefix, table in ((ROOT, lock['sha256']), (ROOT, results['labels']), (SOURCE, lock['meter'])):
        for name, key in table.items():
            assert file_hash(prefix/name) == key
    model, ties = (json.loads((SOURCE/f'{k}.json').read_bytes()) for k in ('model','ties'))
    with np.load(ROOT/'design.npz') as grid:
        ids = dict(grid)
    stats = Counter()
    for law in 'TQRJLBUSX':
        with np.load(ROOT/f'{law}_potential.npz') as d, np.load(ROOT/f'{law}_labels.npz') as y:
            packets = {**dict(d), **dict(y)}
        patterns = list(range(16)) if law in 'TQ' else [0,1,2,4,8]
        np.testing.assert_array_equal(patterns, ids[law+'_patterns'])
        for name in ('seed','keep'):
            np.testing.assert_array_equal(packets[name], ids[law+'_'+name])
        for j in range(8):
            offset = 80*j
            with np.load(ROOT/'bank'/f'{law}_{j:02d}.npz') as f:
                raw = dict(f)
            for k in ('seed','slot','keep'):
                np.testing.assert_array_equal(raw[k], ids[law+'_'+k][offset:offset+80])
            for r in reconstruct(raw, law):
                stats['images'] += r.size//19200
                stats['gray'] += r.size
                if law in 'TQ':
                    radius, count = check_pair(r)
                    assert (radius,count) == (2,16)
                    stats['pairs'] += count
            for start in range(0,80,20):
                use = slice(start,start+20)
                rows = slice(offset+start,offset+start+20)
                left = int(raw['counts'][:start].sum())
                right = left+int(raw['counts'][use].sum())
                block = {k: v[left:right] if k in ('index','pixels') else v[use] for k,v in raw.items()}
                check_block({k:v[rows] for k,v in packets.items()}, block, patterns, model, ties, stats)
        print(law, stats['images'], stats['packets'], flush=True)
        del packets
    assert stats['packets'] == 63360 and stats['images'] == 253440 and stats['pairs'] == 20480
    assert stats['gray']==4866048000
    return dict(source=file_hash(ROOT/'results.json'), bound=results['bound'], counts=dict(stats),
                differences=0)


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:]:
        raise RuntimeError('Enable assertions and run without options')
    path = ROOT/'replay.json'
    output = replay()
    if path.exists():
        assert json.loads(path.read_bytes()) == output
    else:
        path.write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(output)
