"""Unpack-and-run smoke check. Read only the example packets and frozen model."""
import json
from pathlib import Path
import numpy as np
from b4514_predict import HOME, infer


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    root = HOME/'examples'
    expected = json.loads((root/'expected.json').read_text(encoding='utf-8'))
    loaded = {}
    for key,entry in expected.items():
        with np.load(root/(key+'.npz'),allow_pickle=False) as f:
            record = dict(f)
        # Neither the example index nor its expected answer enters inference.
        saved = entry['inference']
        got = infer(record,True)
        np.testing.assert_allclose(got.pop('direction_rad_s'),saved.pop('direction_rad_s'),
                                   rtol=1.e-8,atol=1.e-9)
        assert got==saved,key
        assert infer(record)=={k:v for k,v in got.items() if k!='benchmark'}
        loaded[key] = record
    for law in ('T','Q'):
        for arm in ('flat','ramp','offset'):
            a,b = [loaded[f'{law}_{arm}_{w}'] for w in (0,1)]
            assert all(np.array_equal(a[k],b[k]) for k in a if k!='frames')
            assert np.array_equal(a['frames'],b['frames'])==(arm=='flat')
            if arm=='flat':
                assert infer(a,True)==infer(b,True)
        x = loaded[law+'_ramp_0']
        inv = dict(x,polarity=-x['polarity'])
        np.testing.assert_allclose(infer(x,True)['direction_rad_s'],
                                   -np.array(infer(inv,True)['direction_rad_s']))
        assert infer(x)==infer(inv)
    print('Verified',len(loaded),'independent calls with single stereo packets.')


if __name__=='__main__':
    main()
