"""Tests for the B45.17 status-bit diagnostic, independent of the released images."""
import unittest
from itertools import combinations
import numpy as np
from b4517_status import interval,compare,summarize


class StatusTests(unittest.TestCase):
    def test_all_budgets(self):
        rng=np.random.default_rng(1517800)
        for n in (1,2,3,8):
            a=rng.integers(-8,9,size=(n,2))
            for k in range(n+1):
                totals=[sum(int(x[int(i in s)]) for i,x in enumerate(a))
                        for s in combinations(range(n),k)]
                self.assertEqual(interval(a,k),(min(totals),max(totals)))

    def test_bad_inputs(self):
        for x,k in (([[1,0]],2),([[1,0]],-1),([[1,0]],.2),([[1,2,0]],0),([[2.1,1]],1)):
            with self.assertRaises(ValueError):
                interval(x,k)

    def test_off_by_one_and_integer_type(self):
        a=np.array([[8,0],[7,7],[0,6]],dtype=np.uint8)
        self.assertEqual(interval(a,0),(15,15))
        self.assertEqual(interval(a,1),(7,21))
        self.assertEqual(interval(a,2),(7,21))
        self.assertEqual(interval(a,3),(13,13))

    def test_the_two_decoders_share_the_faults(self):
        x=np.zeros((20,2),int)
        x[0,1]=8
        y=x.copy()
        y[1,1]=1
        # At most one of the two rows can fail. Changing the first affects both equally.
        r=compare(x,y)
        self.assertEqual((r['min_extra'],r['max_extra']),(-1,0))
        self.assertEqual(r['extra_expected_q05'],'-0.05')

    def test_ids_swapped_on_equal_images(self):
        bad=np.zeros((864,4,2,2),bool)
        bad[:,:,0,0]=True
        bad[:,:,1,1]=True
        r,v=summarize(bad,np.ones((864,4),bool))
        self.assertEqual(r['changed'],6912)
        self.assertEqual(r['swapped_identical_pairs'],3456)
        self.assertEqual(r['errors_on_distinct'],0)
        self.assertEqual(r['expected_q05'],'3456.00')
        self.assertEqual(r['min_errors'],r['max_errors'])
        self.assertTrue((v==4).all())

    def test_only_false_reports_do_damage(self):
        bad=np.zeros((864,4,2,2),bool)
        bad[:70,:,:,1]=True
        r,_=summarize(bad,np.zeros((864,4),bool))
        self.assertEqual(r['min_errors'],0)
        self.assertEqual(r['max_errors'],43*8)
        self.assertEqual(r['expected_q05'],'28.00')
        self.assertEqual(r['fixed_by_false'],0)
        self.assertEqual(r['broken_by_false'],70*8)


if __name__=='__main__':
    unittest.main()
