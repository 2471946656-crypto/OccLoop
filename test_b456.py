from itertools import permutations,combinations
import unittest
import numpy as np

from b456_clearance import coefficient, schedule, decode, hungarian, match, chains
from b456_geometry import polygon, linear_limits, example, modes


class Tests(unittest.TestCase):
    def test_hungarian(self):
        rng = np.random.default_rng(45611)
        for n in range(2,8):
            allp = np.array(list(permutations(range(n))))
            for trial in range(8):
                a = rng.normal(size=(n,n))
                if trial%2:
                    a = a.round()
                p = hungarian(a)
                np.testing.assert_array_equal(np.sort(p),np.arange(n))
                self.assertAlmostEqual(a[np.arange(n),p].sum(),a[np.arange(n),allp].sum(1).min())

    def test_schedule(self):
        rng = np.random.default_rng(45612)
        for _ in range(40):
            t = np.cumsum(rng.uniform(.4,1.2,8))
            spacing = rng.uniform(1,10)
            for b,h in [(0,0),(0,1),(1,0),(1,1),(2,1)]:
                best = None
                for budget in range(7):
                    for subset in combinations(range(1,len(t)-1),budget):
                        obs = [0,*subset,len(t)-1]
                        valid = True
                        for missed in combinations(subset,min(len(subset),2*b+h)):
                            remaining = [i for i in obs if i not in missed]
                            if np.diff(t[remaining]).max()>=coefficient(3)*spacing:
                                valid = False
                                break
                        if valid:
                            best = budget
                            break
                    if best is not None:
                        break
                output = schedule(t,3,1.,spacing,bad=b,lost=h)
                self.assertEqual(output['interiors'],best)

    def test_chains(self):
        for n in range(2,25):
            for r in range(1,n):
                pieces = list(chains(n,r))
                self.assertEqual(sorted(i for p in pieces for i in p[1:-1]),list(range(1,n-1)))
                self.assertLessEqual(max(np.diff(p).max() for p in pieces),r)

    def test_rotations(self):
        for n in [2,3,4,5,8,12,24,64]:
            a = polygon(n,0.)
            b = polygon(n,np.pi/n)
            alt = polygon(n,-np.pi/n)
            np.testing.assert_allclose(b,np.roll(alt,-1,axis=0),atol=1.e-12)
            below = polygon(n,.999999*np.pi/n)
            np.testing.assert_array_equal(match(a,below),np.arange(n))
            above = polygon(n,1.000001*np.pi/n)
            np.testing.assert_array_equal(match(a,above),np.roll(np.arange(n),1))
            self.assertEqual(schedule([0.,1.],n,coefficient(n),1.)['status'],'insufficient_grid')
        self.assertGreaterEqual(modes()['min_squared_slack'],-1.e-12)

    def test_corruptions(self):
        rng = np.random.default_rng(45613)
        for n in (2,3,5,9):
            for b,h in [(1,0),(1,1),(2,0),(2,1)]:
                eps = .008
                speed = .47
                distance = 1.
                grid = np.linspace(0.,2.4,31)
                result = schedule(grid,n,speed,distance,eps,b,h)
                t = np.array(result['times'])
                real = polygon(n,2*speed*t*np.sin(np.pi/n))
                for rep in range(12):
                    order = rng.random(real.shape[:2]).argsort(1)
                    inputs = np.take_along_axis(real,order[:,:,None],axis=1)
                    noise = rng.normal(size=inputs.shape)
                    inputs += eps*noise/np.linalg.norm(noise,axis=2,keepdims=True)
                    indices = rng.permutation(np.arange(1,len(t)-1))
                    skipped = indices[b:b+h]
                    inputs[indices[:b]] = polygon(n,-.9)
                    inputs[skipped] = np.nan
                    decoded = decode(inputs,t,speed,distance,eps,b,h,skipped)
                    self.assertEqual(decoded['status'],'conditional')
                    self.assertEqual(decoded['exit_to_entry'],order[0].argsort()[order[-1]].tolist())

    def test_boundary_mixed(self):
        # Same observations after one marked loss and one replacement on either path.
        n = 3
        t = np.linspace(0,1,5)
        a = polygon(n,t*np.pi/n)
        b = polygon(n,-t*np.pi/n)
        obs = a.copy()
        obs[1] = b[1]
        obs[2] = np.nan
        for i in (0,1,3):
            np.testing.assert_allclose(obs[i],b[i] if i==1 else a[i])
        np.testing.assert_allclose(obs[-1],np.roll(b[-1],-1,axis=0),atol=1.e-12)
        self.assertEqual(decode(obs,t,coefficient(n),1.,0.,1,1,[2])['status'],'insufficient_schedule')

    def test_example(self):
        plan,received,result = example()
        self.assertEqual(result['votes_for_winner'],2)
        self.assertEqual(result['exit_to_entry'],[2,1,0])
        self.assertEqual(schedule(**plan)['interiors'],3)
        self.assertEqual(schedule(**plan,rule='half')['indices'],[0,6,7,8,12])
        longer = dict(plan,times=np.arange(19)*.1)
        for rule,num in [('half',6),('endpoint',5),('sharp',3)]:
            self.assertEqual(schedule(**longer,rule=rule)['interiors'],num)
        self.assertEqual(decode(**received),result)

    def test_interpolated_separation(self):
        x = np.array([[[[-1.,0.],[1.,1.]],[[1.,0.],[-1.,1.]]]])
        v,d = linear_limits(x,[0.,1.])
        self.assertEqual(v[0],2.)
        self.assertEqual(d[0],1.)

    def test_boundary_validation(self):
        x = np.array([[[0.],[1.]],[[1.],[0.]]])
        self.assertEqual(decode(x,[0,1],0.,1.,bad=7)['exit_to_entry'],[1,0])
        x[1] += 2.
        self.assertEqual(decode(x,[0,1],0.,1.)['status'],'premises_inconsistent')
        with self.assertRaises(ValueError):
            schedule([1.,0.],3,1.,1.)
        with self.assertRaises(ValueError):
            schedule([0,1],2,1.,1.,error=.5)
        with self.assertRaises(ValueError):
            decode(x,[0,1],1.,1.,lost=1,erased=[0])


if __name__=='__main__':
    unittest.main()
