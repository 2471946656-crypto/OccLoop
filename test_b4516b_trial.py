"""Calibration-free checks on out-of-design apparatus and motion cases."""
import unittest
from itertools import product
from unittest.mock import patch
import numpy as np
from b4516b_reference import brute
from b4516a_clock import Rig
from b4516b_visual import BINS,EVEN,ODD,trajectory
from b4516b_spec import GRID,IDS,PLANS,COST,LAWS,TESTS,STUDY,meter
from b4516b_agent import evaluate,limits
from b4516b_bank import design,capture_many,selected,predictions
from b4516b_score import exact_test,labels,item

same=np.testing.assert_array_equal


class Definitions(unittest.TestCase):
    def test_one_ulp_case(self):
        # Archived diagnostic. Compare scores only. No new labels or design choices.
        from b4516b_dp import decode_grid
        from pathlib import Path
        old=Path(__file__).resolve().parent/'b45'/'bursts'/'trial'/'L_potential.npz'
        with np.load(old) as f:
            idx=295,1,1,3
            xy,r=f['center'][idx],f['rate'][idx]
        for run in (decode_grid,brute):
            x=run(xy,r,PLANS['spread6'],True)
            best=x['scores'][0,0]
            same(best[:,0],[1.,1.])
            np.testing.assert_allclose(best[:,1],[9.836571711659234,9.836523190331075],
                                       rtol=0,atol=2.e-10)
            self.assertEqual(x['answer'][0,0,0],1)
            self.assertEqual(x['feasible'][0],0)

    def test_pair_order(self):
        # Selecting a minimum must never compensate for a violation with a small residual.
        from b4516b_dp import decode_grid
        rng=np.random.default_rng(4516299)
        xy=rng.normal(size=(38,9,2,2))
        r=1.e8*rng.normal(size=(38,9,9))
        for grid in PLANS.values():
            a=decode_grid(xy,r,grid,True,.1336,28)
            b=brute(xy,r,grid,True,.1336,28)
            same(a['answer'],b['answer'])
            same(a['scores'][...,0],b['scores'][...,0])
            np.testing.assert_allclose(a['scores'][...,1],b['scores'][...,1],
                                       rtol=2.e-10,atol=2.e-8)
            wins=a['scores'][...,0].argmin(2)
            clean=a['scores'][:,:,0,0]!=a['scores'][:,:,1,0]
            for x in (a,b):
                slot=x['answer'][:,[0,1,1,2,2],[0,0,1,0,1]]
                same(slot[clean],wins[clean])

    def test_moment(self):
        same(BINS,np.arange(-10000,10001,2000))
        for p in (-1,0,1):
            w=EVEN+p*ODD
            self.assertTrue(w.min()>0)
            self.assertEqual(w.sum(),1760)
            self.assertEqual(w.dot(BINS)/1760,4125*p)
        same((EVEN+ODD)[::-1],EVEN-ODD)

    def test_budget(self):
        same(GRID[IDS],list(PLANS.values()))
        self.assertEqual(len(TESTS),352)
        for name,n in [('partial',8),('arrow',24),('decoder',96),('exclusion',48)]:
            self.assertEqual(sum(k[0]==name for k in TESTS),n)
        self.assertEqual(len(set(COST)),9)

    def test_critical(self):
        m=np.array([[0.,.1,.5,-.2,.9,-1.1,1.4,-1.4],[0.,1.,-1.,.1,1.,-1.,.1,1.]])
        for k,shape in PLANS.items():
            v=limits(m,k)
            for j,e in enumerate([0,8000,10000]):
                rig=Rig([t*5000 for t in shape[1:]],e,22000,100000)
                for i,y in enumerate(m):
                    f=rig.solve(y,1.7,.12)['candidates']
                    self.assertEqual(sum(1<<z for z in f),v['masks'][i,j])

    def test_tail(self):
        self.assertEqual(exact_test(np.ones(14,'i2'),0)['decision'],'fewer')
        self.assertEqual(exact_test(np.ones(13,'i2'),1)['decision'],'unresolved')
        self.assertEqual(exact_test(-np.ones(14,'i2'),2)['decision'],'more')
        self.assertEqual(exact_test(np.zeros(100,'i2'),3)['decision'],'unresolved')


class Optical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        design0=design()
        cls.seed=np.array([1469601000,1469601001,1469601002])
        assert not np.intersect1d(design0['seed'],cls.seed).size
        cls.bank={law:capture_many(law,cls.seed,design0['hom']) for law in LAWS}

    def test_touch(self):
        for law,expected,plan in [('J',6500,1),('P',6500,1),('Y',1000,2),('Z',1000,2)]:
            raw=self.bank[law]
            for i in range(3):
                q=trajectory(law,{k:v[i] for k,v in raw.items()})
                j=int(raw['params'][i,2]<0)
                ids=IDS[plan]
                left=q['fraction'][j,ids].sum(1)
                right=q['fraction'][1-j,ids].sum(1)
                same(left,[0,0,expected,expected,0,0,0,0,0])
                same(right,[0,0,0,0,22000,0,0,0,0])
                self.assertEqual(q['portion'][j,ids[2]].sum(),22000 if law in 'JY' else expected)

    def test_twins(self):
        for law,p in [('J',1),('Y',2)]:
            v=self.bank[law]['values']
            same(v[:,0][:,:,:,IDS[p]],v[:,1][:,:,:,IDS[p]])
        for law,p in [('P',1),('Z',2),('J',2)]:
            v=self.bank[law]['values']
            self.assertTrue((v[:,0][:,:,:,IDS[p]]!=v[:,1][:,:,:,IDS[p]]).any((3,4,5,6)).all())

    def test_paired(self):
        for a,b in [('J','P'),('Y','Z')]:
            for k in self.bank[a]:
                if k!='values':
                    same(self.bank[a][k],self.bank[b][k])

    def test_protocol(self):
        obs=selected(self.bank['P'],0,1,1)
        self.assertEqual(obs['counts'].shape,(6,9,2))
        with self.assertRaises(ValueError):
            evaluate(dict(obs,time=0),'spread6',True,meter())

    def test_scores(self):
        class Buffer:
            def __init__(self,v):
                self.raw=v
            def __enter__(self):
                return self.raw
            def __exit__(self,*args):
                return False
        for law in LAWS:
            raw=dict(self.bank[law],keep=np.ones(3,bool))
            p=predictions(raw,meter())
            with patch('b4516b_score.N',3),patch('b4516b_score.STEP',3),patch('b4516b_score.np.load',return_value=Buffer(raw)):
                y=labels(law,raw,p)
            for a,b,v in product(range(2),range(2),range(3)):
                r=item(law,p,y,raw['keep'],a,b,v)
                if r['witness']:
                    self.assertEqual(r['twins'],3)
                    self.assertTrue(all(m['errors']==3 for m in r['rules'].values()))
                idx=(slice(None),a,b,v)
                if p['valid'][idx].all():
                    grid=list(PLANS.values())[v]
                    loc=p['center'][idx].reshape(-1,9,2,2)
                    read=p['rate'][idx].reshape(-1,9,9)
                    for j,(alpha,d) in enumerate([(.12,25),(.1336,28)]):
                        z=brute(loc,read,grid,b==1,alpha,d)
                        expected=p['answer'][idx].reshape(-1,9,2)
                        same(z['query'],p['query'][idx].ravel())
                        if j:
                            same(z['answer'],expected[:,:6])
                            same(z['feasible'],p['outer'][idx].ravel())
                        else:
                            same(z['answer'][:,3:5],expected[:,7:])
                            same(z['feasible'],p['masks'][idx][...,0].ravel())
                        cost=p['price' if j else 'nominal_price'][idx]
                        np.testing.assert_allclose(z['scores'],cost.reshape(-1,5,2,2),atol=2.e-8,rtol=1.e-10)
                if v==2 and law in STUDY:
                    self.assertEqual(r['coverage']['clock']['correct'],6)


if __name__=='__main__':
    unittest.main()
