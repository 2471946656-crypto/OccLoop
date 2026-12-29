"""Portable two-disc runner functional tests. Only NumPy and the exported artifacts."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'duration'
spec=spec_from_file_location('inspector',ROOT/'inspect_clock.py')
app=module_from_spec(spec)
spec.loader.exec_module(app)


def example(name='reserve6'):
    with np.load(ROOT/(name+'.npz')) as f:
        return dict(f)


class TestApp(unittest.TestCase):
    def test_nine(self):
        a,b=example('spread6'),example()
        for p in [a,b]:
            self.assertEqual(set(p),{'gray','hom','width','polarity','ticks','sensor'})
            self.assertEqual(p['gray'].shape,(9,2,120,160))
        for tag in ['hom','sensor']:
            np.testing.assert_array_equal(a[tag],b[tag])

    def test_query(self):
        a=app.inspect_frames(**example())
        self.assertGreater(a['query_seconds'],0.)
        self.assertLessEqual(a['query_seconds'],2.)
        self.assertNotIn('forced_diagnostic',a)
        for response in [0,1]:
            b=app.inspect_frames(**example(),reported_flip=response)
            self.assertEqual(b['query_index'],a['query_index'])
            self.assertEqual(b['candidates'],a['candidates'])
            self.assertIn(b['forced_diagnostic'],[0,1])

    def test_difference(self):
        a=app.inspect_frames(**example())
        b=app.inspect_frames(**example('spread6'))
        self.assertGreater(a['margin_radians'],0.)
        self.assertLess(b['margin_radians'],0.)
        self.assertEqual(b['candidates'],[0,1])
        self.assertEqual(len(a['candidates']),1)

    def test_duration(self):
        for name in ['spread6','reserve6']:
            packet=example(name)
            r=app.inspect_frames(**packet)
            c=[k for k,x in enumerate(r['required_ms']) if x is not None and x<=100.]
            self.assertEqual(r['candidates'],c)
            self.assertEqual(r['assumed_trigger_ms'],8)
            self.assertEqual(r['assumed_burst_ms'],100)

    def test_degree(self):
        packet=example()
        p=app.inspect_frames(**packet)
        for q in (0,1):
            z=app.inspect_frames(**packet,reported_flip=q)
            self.assertEqual(z['required_ms'],p['required_ms'])
            self.assertEqual(z['forced_diagnostic'],z['candidates'][0])
        with self.assertRaises(ValueError):
            app.inspect_frames(**{**packet,'width':np.linspace(.021,.022,9)})

    def test_camera_format(self):
        a=example()
        for key,v in [('gray',a['gray'][:-1]),('hom',np.zeros((2,3,3))),('width',[.01]*9),
                      ('polarity',[0]*9),('ticks',np.arange(9)),('sensor',2)]:
            with self.assertRaises(ValueError):
                app.inspect_frames(**{**a,key:v})

    def test_empty(self):
        a=example()
        a['gray'][3,0]=0
        with self.assertRaises(ValueError):
            app.inspect_frames(**a)

    def test_request(self):
        for bad in [3,-1,.2,True,'0']:
            with self.assertRaises(ValueError):
                app.inspect_frames(**example(),reported_flip=bad)


if __name__=='__main__':
    unittest.main()
