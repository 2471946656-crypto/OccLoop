import unittest
import numpy as np
from b453_trios import (TAKE,PRIMARY,release,windows,load,infer,tally,sum_counts,compare)


class Tests(unittest.TestCase):
    def test_masks(self):
        m = release()
        self.assertEqual(m['d1'].sum(),11664)
        self.assertEqual(m['d2'].sum(),5832)
        np.testing.assert_array_equal(TAKE,[0,1,2,3,4,41,42,43,44,45,16,29])

    def test_shuffle(self):
        x = np.random.default_rng(45307).uniform(-.4,.4,(200,3,2))
        p,t,_ = windows(x,1,0)
        q,u,_ = windows(x[:,[2,0,1]],1,0)
        np.testing.assert_array_equal(t,u)
        for k in p:
            np.testing.assert_array_equal(p[k],q[k])
            np.testing.assert_array_equal(p[k][:,:10],p['recorded'][:,:10])
        for k in ('near','far','stale'):
            diff = (p[k]!=p['recorded']).any((2,3))
            np.testing.assert_array_equal(diff.sum(1),1)
        alt,y,dup = windows(x,2,0)
        self.assertEqual(alt['double'].shape,(2,12,3,2))

    def test_simple(self):
        # Three stationary, well-separated anonymous targets. No external rows in this test.
        x = np.broadcast_to(np.array([[-.2,.1],[0.,0.],[.2,.1]]),(100,3,2))
        samples,y,dup = windows(x,1,0)
        a,choice = infer(samples['recorded'],*load())
        for k in ('speed','endpoint','isotropic','classical'):
            np.testing.assert_array_equal(a[k],y)
        row = tally(a,choice,y,dup,np.ones(2,bool))
        self.assertEqual(sum_counts([row,row])['n'],4)
        row['errors'][PRIMARY] = 2
        self.assertAlmostEqual(compare([row]*12,'speed',12)['p'],2./4096)


if __name__=='__main__':
    unittest.main()
