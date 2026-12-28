"""Independent small fixtures. These tests never load the held camera bank."""
import unittest
import numpy as np
from b4512_extend import find
from b4512_history_verify import check_negative,check_positive,prefix_order,summarize
from b4512_paircheck import verify


class ChainTest(unittest.TestCase):
    def test_strict_contact_unknown_and_exclusion(self):
        t = np.ones(7,int)
        x = np.zeros((4,8,2))
        x[1,:,0] = np.arange(8)*.04
        # Every adjacent step is under the two-position threshold, while
        # the total displacement exceeds seven steps plus both error radii.
        x[2,:,0] = np.arange(8)*.06
        x[3,:,0] = np.arange(8)*.041
        status,w = find(x,t)
        np.testing.assert_array_equal(status,[1,1,-1,1])
        for i in (0,1,3):
            self.assertTrue(check_positive(x[i],t,w[i]))
            self.assertFalse(check_negative(x[i],t,w[2,:-1]))
        self.assertTrue(check_negative(x[2],t,w[2,:-1]))
        self.assertFalse(check_negative(x[2],t,-w[2,:-1]))
        self.assertFalse(check_positive(x[2],t,x[2]))

    def test_prefix_order(self):
        x = np.zeros((5,2,2))
        x[:,1,0] = .3
        x[[0,2]] = x[[0,2],::-1]
        self.assertEqual(prefix_order(x),[1,0,1,0])
        x[0,:,0] = .12
        self.assertIsNone(prefix_order(x))
        self.assertIsNone(prefix_order(np.zeros_like(x)))

    def test_two_certificates_and_tamper(self):
        p = np.zeros((5,2,2))
        p[:,1] = [.3,0]
        m = p.copy()
        p[2] = -1
        self.assertEqual(verify(p,m,8,0),2)
        with self.assertRaises(ValueError):
            verify(p,m,9,1)
        m[2] = 1
        with self.assertRaises(ValueError):
            verify(p,m,8,0)

    def test_no_conclusion_from_search_failure(self):
        rows = np.array([[81200000,0,0,1,1,1]]*4)
        idx = np.array([[0,0],[0,1],[1,0],[1,1],[2,0],[2,1],[3,0],[3,1]])
        tags = np.array([[1,1],[1,1],[1,1],[0,1],[1,1],[-1,1],[0,0],[-1,0]])
        report = summarize(rows,idx,tags,'R','primary')
        self.assertEqual(report['verified_both'],1)
        self.assertEqual(report['unresolved'],2)
        self.assertEqual(report['singleton'],1)
        self.assertEqual(report['fixed_helped'],1)
        self.assertEqual(report['dp_errors'],4)


if __name__=='__main__':
    unittest.main()
