"""Boundary and adversarial tests for the time allocation proof. Standard library only."""
import math
import unittest
from b4516_schedule import (worst,successors,touched,stamps,profiles,formula,exact,
                             masks,margin,counterexample,recover,from_centers,solution)
from b4516_check import direct,all_gaps,solve


class TestTime(unittest.TestCase):
    def test_triples(self):
        self.assertEqual(formula(400,6,25),(150,(0,100,125,150,250,275,300,400)))
        self.assertEqual(formula(400,7,25)[0],142)
        self.assertEqual(formula(400,3,25)[0],225)
        self.assertEqual(formula(400,5,25)[0],200)

    def test_contact_counts(self):
        self.assertEqual(successors([0,3,7,8,15],5),(3,4,4))
        self.assertEqual(touched((3,4,4),1),[4,4,4,4])
        self.assertEqual(masks([0,3,7,8,15],5),((1,2),(2,3)))
        self.assertEqual(masks([0,3,7,8,15],1),((1,),(2,),(3,)))
        self.assertEqual(masks([0,3,7,8,15],5,0),((),))

    def test_catalan(self):
        self.assertEqual([len(list(profiles(i))) for i in range(8)],[1,1,2,5,14,42,132,429])
        self.assertIsNone(solution(2,[(0,1,1),(1,0,-2)],[],10))
        self.assertEqual(solution(2,[(0,1,2),(1,0,-2)],[],10),(0,2))

    def test_rigid_separation(self):
        for d in range(1,8):
            g,t=formula(80,6,d,minimum=7)
            self.assertEqual(g,exact(80,6,d,minimum=7)[0])
            self.assertEqual(g,direct(t,d))
            self.assertGreaterEqual(min(y-x for x,y in zip(t,t[1:])),7)

    def test_too_few(self):
        self.assertEqual(formula(10,0,5),(10,(0,10)))
        self.assertEqual(formula(10,2,8)[0],10)
        self.assertEqual(exact(10,2,8)[0],10)
        self.assertEqual(masks((0,10),5,3),((),))

    def test_multiburst(self):
        t=formula(87,9,5,b=2)[1]
        self.assertEqual(worst(t,5,2)['gap'],all_gaps(t,5)[2])
        self.assertEqual(masks(t,400,2),(tuple(range(1,10)),))
        self.assertEqual(worst(t,400,2)['gap'],87)

    def test_dense(self):
        with self.assertRaises(ValueError):
            formula(400,6,59)
        g,t=exact(400,6,59)
        self.assertEqual(direct(t,59),g)
        self.assertEqual(all_gaps(t,59)[1],g)

    def test_inputs(self):
        for bad in [(1,2),(0,),(0,1,1),(0,-1,1),(0,True),(0,1.5)]:
            with self.assertRaises(ValueError):
                stamps(bad)
        for params in [(0,0,1),(2,2,1),(3,1,0),(5,1,1,-1)]:
            with self.assertRaises(ValueError):
                exact(*params)


class TestParity(unittest.TestCase):
    def test_equal_threshold(self):
        w=counterexample([0,1],1,0,1.,math.pi/2,0.)
        z=recover([0,1],w['axis'],1,0,1.,math.pi/2,0.)
        self.assertEqual(z['candidates'],(0,1))
        self.assertEqual(margin([0,1],1,0,1.,math.pi/2,0.),0.)

    def test_half_boundary(self):
        w=counterexample([0,2,3,4,6],2,1,.3,1.,.1)
        self.assertEqual(recover(w['ticks'],w['axis'],2,1,.3,1.,.1)['status'],'ambiguous')

    def test_null(self):
        self.assertEqual(recover([0,1],[0.,1.],1,1,1.,0.,.1)['status'],'inconsistent')
        self.assertEqual(recover([0,1],[0.,0.],1,1,1.,0.,.1)['candidates'],(0,))
        self.assertEqual(recover([0,1],[0.,math.pi],1,1,1.,0.,.1)['candidates'],(1,))

    def test_internal_permutation(self):
        points=[[(0.,0.),(1.,0.)],[(1.,0.),(0.,0.)],[(1.,0.),(0.,0.)]]
        z=from_centers([0,2,4],points,1,0,.1,0.,0.)
        self.assertEqual(z['candidates'],(1,))
        points[1].reverse()
        self.assertEqual(from_centers([0,2,4],points,1,0,.1,0.,0.)['candidates'],(1,))

    def test_good_and_bad(self):
        t=formula(400,6,25)[1]
        self.assertGreater(margin(t,25,1,.005,1.7,.12),0.)
        with self.assertRaises(ValueError):
            counterexample(t,25,1,.005,1.7,.12)
        for j in range(1,7):
            y=[(1.7*s*.005+math.pi/2)%math.pi-math.pi/2 for s in t]
            y[j]+=1.
            self.assertEqual(recover(t,y,25,1,.005,1.7,.12)['candidates'],(1,))
            self.assertEqual(solve(t,y,.005,1.7,.12,25,[{t[u]} for u in range(1,7)]),[1])

    def test_simple_chains(self):
        from itertools import combinations
        for b in range(4):
            chains=2*b+1
            for m in range(chains,2*chains+2):
                gap,t=formula(600,m,12,b)
                dt=.004
                alpha=.09
                omega=(math.pi/2-2*alpha-1.e-6)/(gap*dt)
                y=[omega*dt*u+alpha*(-1)**i for i,u in enumerate(t)]
                lifted=[(z+math.pi/2)%math.pi-math.pi/2 for z in y]
                expected=round((y[-1]-lifted[-1])/math.pi)%2
                for fault in combinations(range(1,m+1),b):
                    obs=lifted.copy()
                    for q in fault:
                        obs[q]=math.pi/2 if obs[q]<=0 else -math.pi/2
                    count=0
                    for j in range(1,chains+1):
                        path=[0,*range(j,m+1,chains),m+1]
                        self.assertLessEqual(max(t[k]-t[u] for u,k in zip(path,path[1:])),gap)
                        vote=sum(math.cos(obs[k]-obs[u])<0 for u,k in zip(path,path[1:]))%2
                        count+=vote==expected
                    self.assertGreater(count,b)

    def test_unphysical(self):
        for bad in [[0.,math.nan],[0.,10.],[.3]]:
            with self.assertRaises(ValueError):
                recover([0,2],bad,1,0,.1,1.,0.)
        with self.assertRaises(ValueError):
            recover([0,2],[0.,.5],1,0,.1,1.,math.pi/4)
        with self.assertRaises(ValueError):
            from_centers([0,2],[[[0,0],[0,1]],[[1,1],[1,1]]],1,0,.1,1.,0.)


if __name__=='__main__':
    unittest.main()
