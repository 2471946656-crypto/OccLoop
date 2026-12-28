"""Regression checks on B44.3 paired interventions, including a sampled pixel reconstruction."""
import json
import unittest
import numpy as np

from b443_detour import (ROOT,OUT,IDS,LEVELS,METHODS,file,report,path,limits,
                         optical,TIME,P)


class PairedDetours(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT/'policy.npz',allow_pickle=False) as f:
            cls.d = {k:f[k] for k in f.files}

    def test_source_predictions(self):
        with np.load(OUT/'policy.npz') as f:
            for k in METHODS:
                np.testing.assert_array_equal(self.d[k][:,0],f[k][IDS])
            for k in ('seed','truth','common'):
                np.testing.assert_array_equal(self.d[k],f[k][IDS])
        self.assertTrue(self.d['feasible'][:,0].all())
        self.assertTrue((self.d['common'].sum(1)==72).all())

    def test_eligible_pairs(self):
        stats = json.loads((ROOT/'results.json').read_text())
        m = self.d['common']
        q = self.d['feasible']
        self.assertEqual(stats['levels'],list(LEVELS))
        self.assertEqual(stats['invalid_by_condition'],(m[:,None]&~q).sum((0,2)).tolist())
        for k,keep in [('full',m),('feasible',m&q.all(1)),('paired_zero',m&q[:,2])]:
            self.assertEqual(stats[k],json.loads(json.dumps(report(self.d,keep))))
            for method in METHODS:
                errors = (self.d[method]!=self.d['truth'][:,None,:,None])
                for i,factor in enumerate(LEVELS):
                    a = stats[k][method][str(factor)]
                    self.assertEqual(a['errors'],int(errors[:,i][keep].sum()))
                    self.assertEqual(a['persistent'],int(errors[:,i][keep].all(1).sum()))
                    self.assertEqual(a['corrected']-a['new_errors'],
                                     stats[k][method]['1.0']['errors']-a['errors'])

    def test_pixels_and_bounds(self):
        with np.load(OUT/'design.npz') as f:
            h = f['hom']
        for pos,j in enumerate(IDS):
            i = (13*j+11)%80
            with np.load(file(j)) as f,np.load(ROOT/f'run{j:03d}.npz') as changed:
                for k in ['seed','truth','common','feasible']:
                    np.testing.assert_array_equal(changed[k],self.d[k][pos])
                np.testing.assert_array_equal(changed['levels'],LEVELS)
                np.testing.assert_array_equal(changed['restored'][0],f['restored'])
                seed,y,p = f['seed'][i],f['truth'][i],f['params'][i]
                old,inner = f['frames'][i],changed['inner'][:,i]
                for index,gamma in enumerate(LEVELS):
                    current = p.copy()
                    current[16:18] *= gamma
                    z = path(TIME,current,P[y])
                    d,v,a,b = limits(z)
                    np.testing.assert_allclose(changed['bounds'][index,i],[d,v,a,b])
                    self.assertEqual(bool(changed['feasible'][index,i]),
                                     d>.12 and v<2.6 and a<21 and b>0. and abs(z[...,0]).max()<=.72)
                    *_,img,centers = optical(seed,current,y,h,path)
                    np.testing.assert_array_equal(img[:10],old[:10])
                    np.testing.assert_array_equal(img[10:],inner[index-1] if index else old[10:])
                    np.testing.assert_array_equal(centers,changed['restored'][index,i])


if __name__=='__main__':
    unittest.main()
