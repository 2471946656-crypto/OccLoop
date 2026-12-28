"""Deployed packet interface, published examples and storage integrity."""
import json
import unittest
from hashlib import sha256
import numpy as np
from b4514_predict import HOME, infer
from b4514_quickcheck import main as quickcheck


class SinglePacket(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(HOME/'examples/T_ramp_0.npz',allow_pickle=False) as f:
            cls.x = dict(f)

    def test_all_examples(self):
        quickcheck()

    def test_rejects_side_channels(self):
        x = self.x
        self.assertNotIn('benchmark',infer(x))
        self.assertIsNone(infer(x)['conditional_exit_to_entry'])
        with self.assertRaises(ValueError):
            infer(dict(x,truth=1))
        with self.assertRaises(ValueError):
            infer(dict(x,arm='ramp'))
        with self.assertRaises(ValueError):
            infer(dict(x,frames=x['frames'][:8]))

    def test_missing_and_bad_timestamps(self):
        x = self.x
        f = x['frames'].copy()
        f[0,0] = 0
        self.assertEqual(infer(dict(x,frames=f),True)['status'],'insufficient')
        for k,v in [('times',x['times'][::-1]),('polarity',np.arange(9)),
                    ('width',np.full(9,.05)),('hom',np.zeros((2,3,3)))]:
            with self.assertRaises(ValueError):
                infer(dict(x,**{k:v}))

    def test_swapping_cameras_and_command(self):
        x = self.x
        alt = dict(x,frames=x['frames'][:,::-1],hom=x['hom'][::-1],polarity=-x['polarity'])
        a,b = infer(x,True),infer(alt,True)
        np.testing.assert_allclose(a.pop('direction_rad_s'),b.pop('direction_rad_s'),atol=1.e-11)
        self.assertEqual(a,b)

    def test_sparse_sums(self):
        with np.load(HOME/'bank/test_T_00.npz') as f:
            self.assertEqual(f['counts'].shape,(80,3,2,9,2))
            self.assertEqual(int(f['counts'].sum()),len(f['pixels']))
            self.assertEqual(len(f['pixels']),len(f['index']))

    def test_integrity(self):
        manifest = json.loads((HOME/'reproduction.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['matches'],118)
        self.assertEqual(len(manifest['sha256']),118)
        for name,value in manifest['sha256'].items():
            self.assertEqual(sha256((HOME/name).read_bytes()).hexdigest(),value,name)
        report = json.loads((HOME/'sensor_audit.json').read_text(encoding='utf-8'))
        self.assertEqual(report['different'],0)
        self.assertEqual(report['total'],380160*120*160)


if __name__=='__main__':
    unittest.main()
