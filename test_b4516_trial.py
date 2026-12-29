"""Pre-score tests use only synthetic observations and out-of-design probe identifiers."""
from itertools import product
import unittest
import numpy as np
from b4516_spec import PLANS,GRID,IDS,LAWS,TESTS,COST,TIME,D,OMEGA,ALPHA,meter
from b4516_camera import trajectory
from b4516_schedule import recover
from b4516_dp import decode,certificate
from b4516_reference import brute
from b4516_bank import design,capture_many,predictions,apply,selected
from b4516_score import targets,exact_test,counts

same=np.testing.assert_array_equal


def compare(out,other):
    assert set(out)==set(other)
    for key,values in other.items():
        if key in ['axis','scores']:
            np.testing.assert_allclose(out[key],values,atol=2.e-8,rtol=2.e-11)
        else:
            same(out[key],values)


class TrialGeometry(unittest.TestCase):
    def test_cell_count(self):
        self.assertEqual(len(TESTS),304)
        self.assertEqual(len(set(TESTS)),304)
        self.assertEqual(set(xx[0] for xx in TESTS),{'coverage','total','same_dp','decoder','light','rate'})

    def test_optional_error_envelope(self):
        from b4516_dp import decode_grid
        rng=np.random.default_rng(451603)
        center=rng.standard_normal((8,9,2,2))
        speed=rng.standard_normal((8,9,9)).clip(-2,2)
        grid=PLANS['spread6']
        for a,d in [(ALPHA,25),(.136,28)]:
            sample=decode_grid(center,speed,grid,True,a,d)
            compare(sample,brute(center,speed,grid,True,a,d))
        compare(decode(center,speed,'spread6',True),decode_grid(center,speed,grid,True))

    def test_grid(self):
        same(GRID[IDS],list(PLANS.values()))
        self.assertEqual(PLANS['tight6'],[-50,0,127,132,137,264,269,274,400])
        self.assertEqual(PLANS['spread7'],[0,92,117,142,234,259,284,375,400])
        for grid in PLANS.values():
            self.assertEqual(len(grid),9)
            self.assertGreaterEqual(np.min(np.diff(grid)),5)

    def test_viterbi(self):
        rng=np.random.default_rng(4516193)
        count=23
        for key,timeline in PLANS.items():
            u=rng.uniform(-np.pi/2,np.pi/2,(count,9))
            z=.09*np.stack([np.cos(u),np.sin(u)],2)
            x=np.stack([-z,z],axis=-2)
            speed=rng.uniform(-2,2,(count,9,9))
            for lit in [False,True]:
                out=decode(x,speed,key,lit)
                compare(out,brute(x,speed,timeline,lit))

    def test_sensor_reach(self):
        rng=np.random.default_rng(4516194)
        for plan in PLANS.values():
            t=plan[plan.index(0):]
            y=rng.uniform(-np.pi/2,np.pi/2,(100,len(t)))
            feasible,_=certificate(y,t)
            for j,item in enumerate(y):
                actual=recover(t,item,D,1,TIME,OMEGA,ALPHA)
                self.assertEqual(sum(1<<i for i in actual['candidates']),feasible[j])

    def test_global_constraint(self):
        # Increasing endpoint errors can pass both adjacent tests while violating a long edge.
        from b4516_dp import lifts
        a=np.array([[0.,.35,.70],[0.,.35,.35],[0.,.35,.0]])
        exact,_=lifts(a,np.array([.1,.1]))
        same(exact,[0,1,1])

    def test_permutation(self):
        rng=np.random.default_rng(4516195)
        x=rng.uniform(-1.,1.,(32,9,2,2))
        speed=rng.uniform(-2,2,(len(x),9,9))
        a=decode(x,speed,'spread6',True)
        y=x.copy()
        y[:,4]=y[:,4,::-1]
        b=decode(y,speed,'spread6',True)
        for name in ('one','feasible','pairwise','answer'):
            same(a[name],b[name])

    def test_statistics(self):
        for sign,label in [(-1,'more'),(0,'unresolved'),(1,'fewer')]:
            r=exact_test(np.full(64,sign),0)
            self.assertEqual(r['decision'],label)
            self.assertEqual(r['gain_pp'],sign*50.)
            self.assertEqual(r['p'],2.**-63 if sign else 1.)


class Sensor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g=design()
        seed=np.arange(1468800000,1468800003)
        assert not np.intersect1d(seed,g['seed']).size
        cls.records={}
        for law in LAWS:
            cls.records[law]=capture_many(law,seed,g['hom'])

    def test_truth(self):
        for law,raw in self.records.items():
            for j in range(len(raw['seed'])):
                sample={k:x[j] for k,x in raw.items()}
                q=trajectory(law,sample)
                t=GRID[:,None]/200.+sample['width'][:,None]*np.arange(-4,5)/8
                grid,order=np.unique(t.ravel(),return_index=True)
                w=np.abs(np.diff(q['angle'].reshape(2,-1)[:,order]))/np.diff(grid)
                self.assertLessEqual(w.max(),OMEGA+1.e-8)
                self.assertLessEqual(sample['params'][0]*w.max(),.16)
                self.assertFalse(q['fault'][:,GRID<=0].any())
                for side in q['fault']:
                    ids=GRID[side]
                    if ids.size:
                        self.assertLess(np.ptp(ids),65 if law=='L' else 25)

    def test_worlds(self):
        for law,tag in [('K','tight6'),('E','even6'),('L','spread6'),('L','tight6')]:
            raw=self.records[law]['values']
            ids=IDS[list(PLANS).index(tag)]
            same(raw[:,0][:,:,:,ids],raw[:,1][:,:,:,ids])
        for law in ('K','E'):
            raw=self.records[law]['values']
            y=raw[:,0][:,:,:,IDS[3]]!=raw[:,1][:,:,:,IDS[3]]
            self.assertTrue(y.any((3,4,5,6)).all())

    def test_input_contract(self):
        x=selected(self.records['S'],1,1,3)
        with self.assertRaises(ValueError):
            apply(dict(x,fault=0),'spread6',True,meter())

    def test_same_frame(self):
        x=self.records['K']
        y=selected(x,0,0,0)
        self.assertEqual(y['counts'].shape,(6,9,2))
        decoded=np.zeros((6*9*2,19200),'u1')
        decoded[np.repeat(np.arange(len(decoded)),y['counts'].ravel()),y['index']]=y['pixels']
        for i,grid in enumerate(x['origin']):
            for j,(a,b) in enumerate(grid):
                pixels=decoded.reshape(3,2,9,2,120,160)[i,:,:,j,b:b+40,a:a+40]
                same(pixels,x['values'][i,:,0,0][:,IDS[0],j])

    def test_batch(self):
        for law,raw in self.records.items():
            model=meter()
            p=predictions(raw,model)
            for node,j,k in product(range(5),range(2),range(2)):
                window=(slice(None),j,k,node)
                x=p['center'][window].reshape(-1,9,2,2)
                speed=p['rate'][window].reshape(-1,9,9)
                dp=brute(x,speed,list(PLANS.values())[node],k==1)
                compare({a:p[a][window].reshape(v.shape) for a,v in dp.items()},dp)
                one=apply(selected({q:v[:1] for q,v in raw.items()},j,k,node),list(PLANS)[node],bool(k),model)
                same(one['answer'],p['answer'][0,j,k,node])

    def test_labels(self):
        from unittest.mock import patch
        class Buffer:
            def __init__(self,content):
                self.content=content
            def __enter__(self):
                return self.content
            def __exit__(self,*args):
                return False
        raw=dict(self.records['E'],keep=np.ones(3,bool))
        p=predictions(raw,meter())
        with patch('b4516_score.N',3),patch('b4516_score.STEP',3),patch('b4516_score.np.load',return_value=Buffer(raw)):
            y=targets('E',raw,p)
        for j,k in product(range(2),repeat=2):
            record=counts('E',p,y,raw['keep'],j,k,2)
            self.assertEqual(record['twins'],3)
            self.assertTrue(all(record['policies'][method]['wrong']==3 for method in COST))


if __name__=='__main__':
    unittest.main()
