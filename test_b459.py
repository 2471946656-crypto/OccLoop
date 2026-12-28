import unittest
import numpy as np
from b459_grid import design,ROOT,TICKS,GRID,POLICY,P,D,V,EPS
from b459_score import scenarios,sign
from b459_recheck import guarded
from b456_clearance import decode


class Tests(unittest.TestCase):
    def test_design(self):
        with np.load(ROOT/'design.npz') as f:
            for k,v in design().items():
                np.testing.assert_array_equal(f[k],v)
            np.testing.assert_array_equal(f['C_seed'],f['U_seed'])
            np.testing.assert_array_equal(f['C_keep'],f['U_keep'])
            self.assertEqual(len(set(f['E_seed'].ravel())&set(f['C_seed'].ravel())),0)
        self.assertEqual(POLICY['new'].tolist(),[0,9,10,11,20])
        self.assertEqual(POLICY['old'].tolist(),[0,8,9,10,18,19,20])

    def test_slots(self):
        x = np.zeros((4,2,len(TICKS),3,2))
        x[:,1] = 1
        for ticks in POLICY.values():
            z = scenarios(x,np.searchsorted(TICKS,ticks))
            self.assertEqual(z.shape,(4,len(ticks)-1,len(ticks),3,2))
            self.assertFalse(z[:,:,[0,-1]].any())
            self.assertFalse(z[:,0].any())
            np.testing.assert_array_equal(z[0,1:,1:-1,0,0],np.eye(len(ticks)-2))

    def test_two_implementations(self):
        rng = np.random.default_rng(45911)
        for mode,ticks in POLICY.items():
            t = GRID[ticks]
            offset = np.array([[0.,0.],[1.,0.],[0.,1.]])
            x = offset+rng.normal(size=(30,len(t),3,2))*.005
            sequence = P[rng.integers(0,6,size=x.shape[:2])]
            x = np.take_along_axis(x,sequence[:,:,:,None],axis=2)
            x[::2,1] += 1.
            x[::3,2] -= 1.
            check,_ = guarded(x,t,V,D,EPS,mode!='old')
            for y,code in zip(x,check):
                result = decode(y,t,V,D,EPS,bad=1,rule='sharp' if mode=='old' else 'bounded')
                if code<0:
                    self.assertIsNone(result['exit_to_entry'])
                else:
                    self.assertEqual(result['exit_to_entry'],P[code].tolist())

    def test_sign(self):
        a = np.ones(4,bool)
        b = np.zeros(4,bool)
        self.assertEqual(sign(a,b)['p'],.125)
        self.assertEqual(sign(a,a)['p'],1.)


if __name__=='__main__':
    unittest.main()
