"""Public, NumPy-only contract tests for the B45.15m simulated single-history interface."""
import unittest
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'spectrum'
spec=spec_from_file_location('recover',ROOT/'recover.py')
api=module_from_spec(spec)
spec.loader.exec_module(api)


class TestStandalone(unittest.TestCase):
    def setUp(self):
        with np.load(ROOT/'example.npz') as f:
            self.data=dict(f)
        self.start={k:v if k=='hom' else v[:5] for k,v in self.data.items()}

    def test_color_phase_and_locality(self):
        np.testing.assert_array_equal(api.FILTER[0,:2,:2],[[0,1],[1,2]])
        np.testing.assert_array_equal(api.FILTER[1,:2,:2],[[1,0],[2,1]])
        packet=self.data['gray'][None].copy()
        reference=packet.copy()
        h=self.data['hom'][None]
        a=api._normalize(packet,h)
        b=api._normalize(packet[:,:5],h)
        np.testing.assert_array_equal(a[:,:5],b)
        np.testing.assert_array_equal(a[:,np.arange(9)!=4],reference[:,np.arange(9)!=4])
        np.testing.assert_array_equal(packet,reference)

    def test_exact_packet(self):
        self.assertEqual(set(self.data),{'times','width','polarity','hom','gray'})
        choice=api.schedule(**self.start)
        req=api.query(**self.data)
        np.testing.assert_array_equal(self.data['times'][5:8],choice['supplement_seconds'])
        self.assertTrue(5<=req.index<=8)
        self.assertEqual(self.data['times'][req.index],req.seconds)
        for k in (0,1):
            result=req.resolve(k)
            self.assertIn(result['forced_exit'],result['candidates'])
            self.assertEqual(result['ambiguous'],len(result['candidates'])==2)
        for invalid in (-1,2,.5,'0',None):
            with self.assertRaises(ValueError):
                req.resolve(invalid)

    def test_bad_clock(self):
        with self.assertRaises(ValueError):
            api.schedule(**self.data)
        with self.assertRaises(ValueError):
            api.query(**self.start)
        with self.assertRaises(ValueError):
            api.query(**dict(self.data,times=api.AXIS[:9]))
        with self.assertRaises(ValueError):
            api.schedule(**dict(self.start,times=self.start['times'][::-1]))

    def test_no_oracle(self):
        with self.assertRaises(TypeError):
            api.schedule(**dict(self.start,seed=1))
        with self.assertRaises(TypeError):
            api.query(**dict(self.data,truth=0))
        with self.assertRaises(ValueError):
            api.schedule(**self.start,policy='oracle')

    def test_malformed_input(self):
        d=self.start
        for key,value in [('gray',d['gray'].astype(float)),('hom',np.zeros((2,3,3))),
                          ('width',np.full(5,np.nan)),('polarity',np.zeros(5)),
                          ('gray',np.zeros_like(d['gray']))]:
            with self.assertRaises(ValueError):
                api.schedule(**dict(d,**{key:value}))
        blank=d['gray'].copy()
        blank[3,0]=0
        with self.assertRaises(ValueError):
            api.schedule(**dict(d,gray=blank))

    def test_set_is_not_a_label(self):
        a=api.Request(6,.75,3,np.array([0,1]))
        for k in [0,1]:
            self.assertEqual(a.resolve(k)['candidates'],[0,1])
            self.assertTrue(a.resolve(k)['ambiguous'])
            self.assertEqual(a.resolve(k)['forced_exit'],k)
        b=api.Request(5,.375,1,np.array([0,0]))
        self.assertFalse(b.resolve(0)['ambiguous'])
        self.assertEqual(b.resolve(1)['candidates'],[0])

    def test_verify_published_prefix(self):
        for name in ('logit48','fisher48','fisher16','weighted'):
            x=api.schedule(**self.start,policy=name)
            self.assertIn(x['clock'],'AB')
            self.assertTrue(np.isfinite(x['margin']))
            self.assertEqual(x['clock']=='B',x['margin']>=0.)


if __name__=='__main__':
    unittest.main()
