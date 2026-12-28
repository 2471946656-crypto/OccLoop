import json
import unittest
from xml.etree import ElementTree
import numpy as np
from b443_identification import check
from b443_figure import plot
from b443_twins import OUT,TWIN,SEEDS,MASK,name,carrier,truth,envelope,P,path,TAU,IDX,STANDARD


class Visibility(unittest.TestCase):
    def test_shutter_support(self):
        self.assertLess(TAU,STANDARD[0]-.033)
        self.assertGreater(1-TAU,STANDARD[1]+.033)
        d,v,a,y = envelope()
        self.assertGreater(d,.12)
        self.assertLess(v,2.6)
        self.assertLess(a,21.)
        self.assertGreater(y,0.)

    def test_replay(self):
        stats,records = check()
        self.assertEqual(stats,json.loads((TWIN/'results.json').read_text()))
        with np.load(TWIN/'policy.npz') as f:
            for k,r in records.items():
                np.testing.assert_array_equal(r,f[k])
        self.assertEqual(stats['decisions'],1152)
        self.assertEqual(stats['shifted_duplicated_quartet_draws'],0)
        self.assertEqual(stats['standard_capped']['errors'],stats['minimum_errors'])

    def test_all_pixels(self):
        with np.load(OUT/'design.npz') as f:
            hom = f['hom']
        for idx in range(0,len(SEEDS),10):
            with np.load(name(idx)) as f:
                block = {k:f[k] for k in f.files}
            np.testing.assert_array_equal(block['common'],MASK[idx:idx+10])
            for i,seed in enumerate(SEEDS[idx:idx+10]):
                data = carrier(seed,hom)
                for k,r in data.items():
                    np.testing.assert_array_equal(r,block[k][i])
                # Identity labels also follow from sorting the exact final positions.
                for p,y in zip(data['params'],data['truth']):
                    z = path([0.,1.],p)
                    np.testing.assert_array_equal(z[0,:,0].argsort(),np.arange(3))
                    np.testing.assert_array_equal(z[-1,:,0].argsort(),P[y])

    def test_figure(self):
        doc = (TWIN/'histories.svg').read_text(encoding='utf-8')
        self.assertEqual(doc,plot())
        root = ElementTree.fromstring(doc)
        self.assertEqual(len(root.findall('.//{*}polyline')),12)


if __name__=='__main__':
    unittest.main()
