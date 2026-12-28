"""Independent small examples. No archive downloads."""
from itertools import combinations, permutations
import json
from pathlib import Path
import unittest
import numpy as np

from b455_fault import plan,check,cover,violation,conflict,thresholds
from b455_audit import prefix_optimum


def subsets(items, stop):
    for k in range(min(len(items),stop)+1):
        yield from combinations(items,k)


def labels(x,t,cap,error=0.):
    # Enumerate every absolute ID ordering after each observation.
    n = x.shape[1]
    reachable = {tuple(range(n))}
    for i in range(1,len(t)):
        after = set()
        for before in reachable:
            for order in permutations(range(n)):
                d = np.linalg.norm(x[i-1,list(before)]-x[i,list(order)],axis=1)
                if d.max() <= (t[i]-t[i-1])*(cap+1.e-10)+2*error:
                    after.add(order)
        reachable = after
    return {tuple(np.argsort(p)) for p in reachable}


def brute(x,t,cap,bad,error=0.):
    pool = set()
    for missing in subsets(range(1,len(x)-1),bad):
        take = [j for j in range(len(t)) if j not in missing]
        pool |= labels(x[take],t[take],cap,error)
    return pool


def verify_witness(w,v,lost,bad):
    assert len(w['erased']) <= lost
    received = w['received']
    assert w['exit_to_entry'][0] != w['exit_to_entry'][1]
    t = np.array(w['complete_times'])
    for path,mask,exit_ids in zip(w['paths_in_entrance_order'],w['suspect_in_each'],w['exit_to_entry']):
        a = np.array(path)
        assert (np.linalg.norm(np.diff(a,axis=0),axis=-1)/np.diff(t)[:,None] <= v+1.1e-10).all()
        assert len(mask) <= bad
        np.testing.assert_allclose(a[0],received['positions'][0])
        np.testing.assert_allclose(a[-1,exit_ids],received['positions'][-1])
        for j,positions in zip(received['times'],received['positions']):
            k = int(np.flatnonzero(t==j)[0])
            if k not in mask:
                np.testing.assert_allclose(sorted(a[k].tolist()),sorted(positions),atol=1.e-10)
    assert check(**received,bad=bad)['status']=='ambiguous'


class Tests(unittest.TestCase):
    def test_exhaustive_schedules(self):
        rng = np.random.default_rng(45501)
        feasible = [0]*4
        impossible = [0]*4
        for sample in range(32):
            t = np.cumsum(rng.uniform(.8,1.2,6))
            x = rng.uniform(-.12,.12,(6,2,2)).cumsum(0)
            x[:,1,0] += (sample%16)*.13
            v = .26
            for j in range(len(t)):
                x[j] = x[j,rng.permutation(2)]
            times = list(range(1,len(t)-1))
            ends = (0,len(t)-1)
            candidates = list(subsets(times,len(times)))
            legal = {}
            for s in candidates:
                ids = [ends[0],*s,ends[1]]
                legal[s] = labels(x[ids],t[ids],v)
                self.assertTrue(legal[s])
            last = thresholds(x[None],t,v)[0][0]
            for k,(h,b) in enumerate([(0,0),(1,0),(0,1),(1,1)]):
                best = []
                counter = False
                for s in candidates:
                    ids = [0,*s,len(t)-1]
                    robust = all(len(legal[tuple(i for i in s if i not in gone)])==1
                                 for gone in subsets(s,h+2*b))
                    self.assertEqual(robust,violation(last,ids,1+h+2*b) is None)
                    if robust:
                        best.append(s)
                    elif not counter:
                        verify_witness(conflict(x,t,v,ids,b,h),v,h,b)
                        counter = True
                result = plan(x,t,v,b,h)
                if best:
                    feasible[k] += 1
                    ids = result['indices']
                    self.assertEqual(result['interiors'],min(map(len,best)))
                    self.assertIn(tuple(ids[1:-1]),best)
                    self.assertIsNone(conflict(x,t,v,ids,b,h))
                else:
                    impossible[k] += 1
                    self.assertEqual(result['status'],'insufficient_grid')
                    verify_witness(conflict(x,t,v,list(range(len(t))),b,h),v,h,b)
        self.assertTrue(all(feasible) and all(impossible))

    def test_cover_against_all_conflict_patterns(self):
        # Every monotone conflict frontier on a 7-time grid, including ties.
        rows = []
        def add(prev):
            if len(prev)==7:
                rows.append(prev)
                return
            for j in range(prev[-1],len(prev)):
                add([*prev,j])
        add([-1])
        self.assertEqual(len(rows),429)
        last = np.array(rows)
        for demand in range(1,6):
            cost = prefix_optimum(last,demand)
            answer = np.full(len(rows),-1)
            for s in subsets(range(1,6),5):
                chosen = np.zeros(7,int)
                chosen[list(s)] = 1
                count = chosen.cumsum()
                ok = ((last[:,1:]<0)|(count[:-1]-count[last[:,1:]]>=demand)).all(1)
                answer[ok & (answer<0)] = len(s)
            np.testing.assert_array_equal(cost,answer)
            for row,value in zip(rows,answer):
                opt,_ = cover(row,demand)
                self.assertEqual(-1 if opt is None else len(opt),value)

    def test_decoder(self):
        rng = np.random.default_rng(45502)
        found = set()
        for n in (2,3,4):
            for k in range(20):
                x = rng.normal(0,.10,(6,n,2)).cumsum(0)
                x[:,:,0] += np.arange(n)[None]*rng.uniform(.2,1.8)
                t = np.cumsum(rng.uniform(.6,1.2,6))
                x[k%4+1] += rng.uniform(-2.,2.)*(k%3==0)
                for b in range(3):
                    e = .045*(k%2)
                    v = .16 + .09*(k%4)
                    pool = brute(x,t,v,b,e)
                    result = check(x,t,v,b,e)
                    status = ['infeasible','unique','ambiguous'][min(len(pool),2)]
                    self.assertEqual(result['status'],status)
                    if len(pool)==1:
                        self.assertEqual(tuple(result['exit_to_entry']),next(iter(pool)))
                    found.add(status)
        self.assertEqual(len(found),3)

    def test_mixed_corruption(self):
        # Both paths satisfy the cap and produce the same observations.
        x = np.zeros((5,3,2))
        x[:,1,0] = .9
        x[:,2,1] = 3.
        x[1::2] = x[1::2,::-1]
        v = .24
        t = np.arange(5)
        self.assertEqual(plan(x,t,v,1,0)['interiors'],3)
        self.assertEqual(plan(x,t,v,0,1)['interiors'],2)
        self.assertEqual(plan(x,t,v,0,0)['interiors'],1)
        for h,b in [(1,1),(0,2),(3,0)]:
            verify_witness(conflict(x,t,v,list(range(5)),b,h),v,h,b)
        self.assertIsNone(conflict(x,t,v,list(range(5)),1,0))

    def test_example(self):
        f = Path(__file__).resolve().parent/'b45/budget/example.json'
        args = json.loads(f.read_text())
        self.assertEqual(check(**args)['exit_to_entry'],[1,0])
        self.assertEqual(plan(**args)['interval'],[0,3])
        w = conflict(**args,schedule=list(range(6)))
        verify_witness(w,args['cap'],0,1)
        self.assertEqual(w['suspect_in_each'],[[1],[2]])

    def test_two_timestamps_and_ties(self):
        t = [0.,2.]
        x = [[[0.],[1.]]]*2
        self.assertEqual(plan(x,t,.5)['status'],'insufficient_grid')
        self.assertEqual(plan(x,t,.49,bad=10,lost=5)['interiors'],0)
        self.assertEqual(check(x,t,.49,bad=100)['exit_to_entry'],[0,1])
        self.assertEqual(check(x,t,.50)['status'],'ambiguous')
        self.assertEqual(check(x,t,.49,error=.011)['status'],'ambiguous')
        self.assertEqual(plan(np.zeros((4,2,2)),range(4),0)['status'],'insufficient_grid')
        with self.assertRaises(ValueError):
            plan(x,[0.,0.],1.)
        with self.assertRaises(ValueError):
            plan(np.arange(8).reshape(4,2,1),range(4),1.)
        with self.assertRaises(ValueError):
            check(x,t,1.,-1)
        with self.assertRaises(ValueError):
            conflict(x,t,1.,[0,0,1])

    def test_interior_dropout(self):
        x = np.zeros((5,2,1))
        x[:,1] = 10.
        x[3] += 100.
        self.assertEqual(check(x,range(5),1.,0)['status'],'infeasible')
        self.assertEqual(check(x,range(5),1.,1)['status'],'unique')
        x[0] += 200.
        self.assertEqual(check(x,range(5),1.,2)['status'],'infeasible')


if __name__=='__main__':
    unittest.main()
