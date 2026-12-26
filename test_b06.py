import unittest
from b06_run import np, features, P, cell, OUT
from zipfile import ZipFile


class GroupTest(unittest.TestCase):
    def test_shift(self):
        a = np.arange(15,dtype=float).reshape(3,5)
        np.testing.assert_allclose(features(a,a),features(a,a+[80,0,-12,3,20]))

    def test_symmetry(self):
        a = np.zeros((3,5))
        a[:,1] = np.arange(3)*21
        with np.load(OUT/'loop3.npz') as data:
            p = cell.forward(list(data.values()),features(a,a)[None,:,:6],3)[0]
        np.testing.assert_allclose(p,1/len(P))

    def test_frames(self):
        for name,n in [('inputs',721),('extra',200)]:
            with ZipFile(OUT/f'{name}.zip') as z:
                self.assertEqual(sum(s.endswith('.png') for s in z.namelist()),14*n)
                self.assertIsNone(z.testzip())
