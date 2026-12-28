from itertools import combinations, product
import unittest
import numpy as np

from b454_budget import (selected,classify,grid,dense_minimum,feasible_graph,shortest,farthest,
                         safe_next,causal_counts,widest_two)
from b454_audit import evaluate,nested


def exhaustive(x,v):
    # Two targets. Enumerate all interior subsets and every absolute label ordering.
    t = len(x)
    for budget in range(t-1):
        for picks in combinations(range(1,t-1),budget):
            indices = [0,*picks,t-1]
            legal = set()
            for bits in product([False,True],repeat=len(indices)-1):
                z = np.stack([x[i,::-1] if b else x[i] for i,b in zip(indices,[False,*bits])])
                speed = np.linalg.norm(np.diff(z,axis=0),axis=-1)/np.diff(indices)[:,None]
                if speed.max()<=v+1e-10:
                    legal.add(bits[-1])
            if len(legal)==1:
                return budget
    return -1


class Tests(unittest.TestCase):
    def test_minimum(self):
        x = np.random.default_rng(8124).normal(0,.15,(34,6,2,2)).cumsum(1)
        x[:,:,0,0] += np.linspace(0,2.5,len(x))[:,None]
        lo,hi = grid(x)
        v = np.linalg.norm(np.diff(x,axis=1),axis=-1).max((1,2))
        graph = feasible_graph(lo,hi,v)
        expected = np.array([exhaustive(a,b) for a,b in zip(x,v)])
        self.assertGreater(len(np.unique(expected)),2)
        np.testing.assert_array_equal(expected,shortest(graph))
        np.testing.assert_array_equal(expected,farthest(graph))
        np.testing.assert_array_equal((expected>=0)&(expected<=2),widest_two(hi)>v+1e-10)
        safe = causal_counts(x,v)
        for s,r,cap in zip(safe,x,v):
            t,k = 0,-1
            while t is not None and t<len(r)-1:
                t = safe_next(r[t],cap,t,len(r)-1)
                k += 1
            self.assertEqual(s,-1 if t is None else k)

    def test_ties(self):
        x = np.zeros((1,6,3,2))
        lo,hi = grid(x)
        self.assertEqual(shortest(feasible_graph(lo,hi,0))[0],-1)
        self.assertEqual(classify(selected(x,np.arange(6)),0)[0],0)
        z = np.tile(np.array([[[[0.,0.],[1.,0.]]]]),(1,6,1,1))
        a = selected(z[:,[0,-1]],[0,5])
        self.assertEqual(classify(a,.20)[0],0)
        self.assertEqual(classify(a,.19)[0],1)
        lo,hi = grid(z)
        self.assertEqual(shortest(feasible_graph(lo,hi,.20))[0],1)

    def test_no_dense_path(self):
        x = np.zeros((1,6,3,2))
        x[:,2] += 10.
        lo,hi = grid(x)
        self.assertGreater(dense_minimum(lo)[0],5.)
        with self.assertRaises(ValueError):
            feasible_graph(lo,hi,1.)
        with self.assertRaises(ValueError):
            selected(x,[0,2,1,3,4,5])

    def test_full(self):
        for n in [2,3,5]:
            a = np.random.default_rng(n).normal(size=(5,38,n,3))*.01+np.arange(n)[None,None,:,None]
            cap = np.linalg.norm(np.diff(a,axis=1),axis=-1).max((1,2))
            y = np.tile(np.arange(n),(5,1))
            z = evaluate(a,y,cap,[12,25])
            self.assertTrue(z['cert_36'].all())
            self.assertFalse(z['error_2'].any())

    def test_linear_plan(self):
        from b454_budget import minimum,check
        rng = np.random.default_rng(45421)
        for _ in range(50):
            t = np.cumsum(rng.uniform(.3,1.3,8))
            x = rng.normal(0,.09,(8,3,2)).cumsum(0)
            x += rng.uniform(-1.,1.,(1,3,2))
            first = np.linalg.norm(np.diff(x,axis=0),axis=2)
            v = (first/np.diff(t)[:,None]).max()
            graph = np.zeros((1,8,8),bool)
            for a,b in combinations(range(8),2):
                graph[0,a,b] = check(x[[a,b]],t[[a,b]],v)['status']=='unique'
            oracle = shortest(graph)[0]
            result = minimum(x,t,v)
            if oracle<0:
                self.assertEqual(result['status'],'ambiguous_even_dense')
                self.assertNotEqual(*result['exit_witnesses'])
            else:
                self.assertEqual(result['interiors'],oracle)
                self.assertEqual(result['exit_to_entry'],[0,1,2])
                self.assertLessEqual(result['interval_tests'],2*len(t))

    def test_selected_errors(self):
        from b454_budget import minimum,check
        x = np.array([[[0.],[1.]],[[1.],[0.]]])
        self.assertEqual(check(x,[0.,1.],.6)['exit_to_entry'],[1,0])
        self.assertEqual(check(x,[0.,1.],.6,.2)['status'],'ambiguous')
        self.assertEqual(minimum(x+np.array([0.,2.])[:,None,None],[0.,1.],.6)['status'],'infeasible')
        with self.assertRaises(ValueError):
            check(x,[0.,1.],.6,-.01)

    def test_nested(self):
        sets = dict(nested(37,[12,25]))
        np.testing.assert_array_equal(sets[2],[0,12,25,37])
        np.testing.assert_array_equal(sets[36],np.arange(38))


if __name__=='__main__':
    unittest.main()
