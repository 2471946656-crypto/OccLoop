"""Resume the Windows score without regenerating the sealed, completed prefix.

For a new, empty checkout use b4517_score.py directly, or b4517_portability.py
on a platform with different last-place rounding. Never overwrite a first score.
"""
import json
from unittest.mock import patch
import numpy as np
import b4517_cloud as checks
import b4517_score as score


def main():
    if not __debug__ or (checks.ROOT/'results.json').exists():
        raise RuntimeError('Keep the first score and its assertions')
    lock=checks.inputs()
    path=checks.ROOT/'checkpoint.json'
    if checks.sha(path)!='bba187f5f74823079bff0849dc7d425e07d62f863f07d5c790291182bec74cf5':
        raise ValueError('Check the pause inventory')
    checkpoint=json.loads(path.read_bytes())
    expected=checkpoint['files']
    assert checkpoint['bound']==checks.BOUND
    names=[s+'_labels.npz' for s in lock['conditions']]
    assert set(expected)==set(names[:34])
    existing={p.name for p in checks.ROOT.glob('*_labels.npz')}
    assert set(expected)<=existing and existing==set(names[:len(existing)])
    generate=score.labels
    for name,value in expected.items():
        assert checks.sha(checks.ROOT/name)==value
    print('Checkpoints verified',len(expected),flush=True)

    def read_or_generate(law,field,state,arm,d,g):
        name=law+field+state+arm+'_labels.npz'
        if name not in expected:
            # The original score compares any later existing labels to a full
            # recomputation before it accepts them. Do not silently trust them.
            return generate(law,field,state,arm,d,g)
        source=checks.ROOT/name
        assert checks.sha(source)==expected[name]
        with np.load(source,allow_pickle=False) as f:
            y=dict(f)
        assert y['truth'].shape==(960,3,2) and y['true_paths'].shape==(960,3,2,24)
        assert all(len(a)==960 and a.dtype.kind in 'buif' and np.isfinite(a).all() for a in y.values())
        return y

    with patch.object(score,'labels',read_or_generate):
        score.main()
    for name,value in expected.items():
        assert checks.sha(checks.ROOT/name)==value


if __name__=='__main__':
    main()
