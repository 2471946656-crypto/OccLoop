import unittest
import json
from itertools import product
import numpy as np
import b4511_forecast as f
import b4511_score as s
from b4511_witness import witness


def brute(obs,times):
    """Explicit path costs, independent of the last-two-state recursion."""
    traces = []
    for bits in product([0,1],repeat=len(times)-1):
        a = np.array([b[::-1] if k else b for b,k in zip(obs,(0,)+bits)])
        step = np.diff(times)/15
        v = np.diff(a,axis=0)/step[:,None,None]
        kin = (np.square(v)*step[:,None,None]).sum()
        acc = (np.square(np.diff(v,axis=0))/(step[1:]+step[:-1])[:,None,None]).sum()
        traces.append((bits[-1],kin,kin+.08*acc))
    return np.stack([np.min([r[1:] for r in traces if r[0]==q],axis=0) for q in range(2)]).T


class TestForecast(unittest.TestCase):
    def test_prefix_only_and_order(self):
        rng = np.random.default_rng(451122)
        for n in (2,3):
            x = rng.random((60,15,n,2))
            a = f.prefix_and_reference(x,1)
            x[:,5:] = x[:,4:5]
            b = f.prefix_and_reference(x[:,:,::-1],1)
            np.testing.assert_array_equal(a['x'],b['x'])
            np.testing.assert_array_equal(a['past'],b['past'])
            self.assertFalse(a['qualified'].any())
            self.assertTrue(b['qualified'].all())
            with self.assertRaises(ValueError):
                f.features(x[:,:6])

    def test_shared_prefix_witness(self):
        x = witness()
        a = f.prefix_and_reference(x,0)
        np.testing.assert_array_equal(a['x'][0],a['x'][1])
        np.testing.assert_array_equal(a['past'],[True,True])
        np.testing.assert_array_equal(a['qualified'],[True,False])
        obs,truth = s.observations(x,0)
        np.testing.assert_array_equal(obs[0],obs[1])
        np.testing.assert_array_equal(truth,[False,True])
        np.testing.assert_array_equal(s.predict(obs).sum(0),np.zeros(5))
        speed,dist = f.linear_limits(x[:,4:],np.arange(9))
        np.testing.assert_allclose(speed,[0,.2])
        np.testing.assert_allclose(dist,[.4,.2*np.sqrt(3)])

    def test_bridge_local_stronger_than_whole(self):
        # A fast early step and a late near approach occur in separate checks.
        x = np.zeros((1,9,2,2))
        x[0,:,1,0] = 1
        x[:,:, :,1] = np.array([0,.14,.14,.14,.14,.14,.14,.14,.14])[None,:,None]
        x[0,6:,0,0] = [.07,.14,.21]
        x[0,6:,1,0] = [ .93,.86,.79]
        q,w=f.event(x)
        self.assertTrue(q[0] and not w[0])

    def test_ties_and_inactive_thresholds(self):
        y = np.array([0,1,1,0],bool)
        self.assertEqual(f.auc(y,np.ones(4)),.5)
        self.assertEqual(f.auc(y,np.array([0.,0.,1.,0.])),.75)
        self.assertIsNone(f.auc(np.ones(4,bool),np.ones(4)))
        self.assertIsNone(f.calibrate(np.r_[np.ones(100,bool),np.zeros(10,bool)],np.ones(110)))
        v = np.r_[np.ones(95,bool),np.zeros(5,bool),False,False]
        self.assertEqual(f.calibrate(v,np.arange(102)[::-1]),2)
        self.assertIsNone(f.calibrate(np.ones(99,bool),np.arange(99)))

    def test_costs_against_exhaustive(self):
        x = np.random.default_rng(45112).normal(size=(30,5,2,2))
        for keep in [[0,1,2,3,4],[0,1,3,4],[0,2,3,4],[0,1,2,4]]:
            ts=s.SLOTS[keep]
            correct=np.stack([brute(a[keep],ts) for a in x])
            actual=np.stack(s.path_cost(x[:,keep],ts),axis=1)
            np.testing.assert_allclose(correct,actual,rtol=2.e-13,atol=1.e-11)

    def test_one_corruption(self):
        rng=np.random.default_rng(10511)
        x=rng.normal(size=(160,9,2,2))*.01+np.array([[0.,0.],[1.,0.]])
        mask=f.event(x)[0]
        self.assertTrue(mask.all())
        for k in (1,2,3):
            obs=x[:,s.SLOTS]
            obs[:,k]=rng.normal(size=(len(x),2,2))
            obs[::2,-1]=obs[::2,-1,::-1].copy()
            np.testing.assert_array_equal(s.predict(obs)[:,4],np.arange(len(x))%2==0)

    def test_fixed_masks_and_constants(self):
        with np.load(f.ROOT/'masks.npz',allow_pickle=False) as z:
            for n in (2,3):
                np.testing.assert_array_equal(f.masks(n),z[f'n{n}'])
                self.assertTrue(np.all(z[f'n{n}'].sum(1)==3240))
        m = json.loads((f.ROOT/'model.json').read_text())
        self.assertEqual(m['names'],f.INPUTS)
        self.assertEqual(m['train_windows'],8*3240)
        self.assertEqual(m['calibration_windows'],4*3240)
        self.assertEqual(m['archive_hash'],f.SHA)
        self.assertIsNone(m['thresholds']['logistic'])
        self.assertIsNone(m['thresholds']['geometry'])

    def test_trial_inference(self):
        a = [dict(flags={k:dict(meets_target=False) for k in ['past','logistic','geometry']},
                  auc=dict(logistic=.95,geometry=.85)) for _ in range(10)]
        s1=s.inference(a)['rank_comparison']
        self.assertEqual(s1['sign_flip_p'],2/1024)
        self.assertTrue(s1['passed'])
        a[0]['auc']['logistic']=None
        self.assertIsNone(s.inference(a)['rank_comparison'])
