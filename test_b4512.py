"""Tests use analytic examples and independent out-of-study fixtures only."""
from collections import Counter
import json
import unittest
import numpy as np

from b4512_grid import ROOT, OBS, ERROR, V, SELECT, design
from b4512_lens import classify, track_cuts, CUTS, diagnose
from b4512_verify import primal, strict_exclusion, feasible_link, linked
from b4512_score import infer, predict, evaluate, history_cap
from b4512_recheck import direct_assignments, exact_controls, old_mask


class LensTest(unittest.TestCase):
    def setUp(self):
        self.row = json.loads((ROOT/'example.json').read_text())
        self.x = np.array([self.row['positions']],float)
        self.t = np.array(self.row['times'])

    def test_all_triples_can_still_leave_a_false_exit(self):
        result = diagnose(**self.row)
        answers = result['candidates']
        self.assertEqual(answers['triples'],[[0,1],[1,0]])
        self.assertEqual(answers['joint'],[[1,0]])
        self.assertEqual(result['reasons'][8],11)
        masks,r,w = classify(self.x,self.t,1.,1.)
        stats = Counter()
        direct = direct_assignments(self.x,self.t,np.ones(1),1.,r,w,stats)
        np.testing.assert_array_equal(masks,direct)
        self.assertEqual(stats['unverified_exclusions']+stats['unverified_links'],0)
        self.assertEqual(stats['negative_witnesses'],23)
        self.assertEqual(stats['positive_track_witnesses'],2)

    def test_constructive_truth(self):
        t = self.t[[0,1,3,4]]
        y = self.x[0,[0,1,3,4]].copy()
        y[2:] = y[2:,::-1].copy()
        a = np.array([[0,-.994],[0,.003],[-.25,0],[-1,0]])
        b = np.array([[2.25,0],[1.9,0],[1.5,.003],[1.5,-.994]])
        true = np.stack([a,b],1)
        self.assertLess(np.linalg.norm(true-y,axis=2).max(),1)
        self.assertLess(np.linalg.norm(np.diff(true,axis=0),axis=2).max(),1)
        for z,q in zip(y.transpose(1,0,2),(a,b)):
            self.assertTrue(feasible_link(z,t,1.,1.,q[1:3]))
            self.assertFalse(feasible_link(z,t,1.,1.,q[1:3]+10))

    def test_witness_does_not_depend_on_a_floating_gap(self):
        t = self.t[[0,1,3,4]]
        y = self.x[0,[0,1,3,4],0]
        reason,w = track_cuts(y[None],t,np.ones(1),1.)
        self.assertEqual(reason[0],11)
        self.assertTrue(strict_exclusion(y,t,1.,1.,11,w[0]))
        self.assertFalse(strict_exclusion(y,t,1.,1.,11,(0.,0.)))
        self.assertFalse(strict_exclusion(y,t,1.,1.,11,(-1.,.5)))

    def test_contact_static_and_concentric(self):
        t = np.arange(4.)
        # Closed disk tangencies, singleton intersections and zero cap.
        y = np.array([[[0,0],[3,0],[4,0],[7,0]],
                      [[0,0],[3,0],[2,0],[5,0]],
                      [[0,0],[0,0],[0,0],[0,0]],
                      [[-1,0],[1,0],[-1,0],[1,0]]],float)
        v = np.array([1.,1.,0.,0.])
        reasons,w = track_cuts(y,t,v,1.)
        np.testing.assert_array_equal(reasons,[6,0,0,0])
        np.testing.assert_array_equal(primal(y,t,v,1.)[:,3],reasons==0)
        self.assertTrue(strict_exclusion(y[0],t,1.,1.,reasons[0],w[0]))
        # Both lenses tangent. A perpendicular difference forces joint rejection.
        hard = np.array([[[0,-2],[0,1],[1.5,1],[1.5,-2]]])
        code,w = track_cuts(hard,t,np.ones(1),1.)
        self.assertEqual(code[0],11)
        self.assertTrue(strict_exclusion(hard[0],t,1.,1.,11,w[0]))

    def test_anonymous_symmetries(self):
        for k in range(5):
            x = self.x.copy()
            x[:,k] = x[:,k,::-1].copy()
            pred = classify(x,self.t,1.,1.)[0][0,-1]
            self.assertEqual(pred,1 if k in (0,4) else 2)
        x = 3*self.x[...,::-1]+np.array([2.1,.5])
        np.testing.assert_array_equal(classify(x,2*self.t,1.5,3.)[0],[[3,3,3,2]])
        np.testing.assert_array_equal(classify(x[:,::-1],-2*self.t[::-1],1.5,3.)[0],[[3,3,3,2]])

    def test_independent_geometry_and_exact_witnesses(self):
        rng = np.random.default_rng(451290)
        for e in (0.,.06,.13):
            y = rng.normal(size=(1500,4,2))*.115
            v = rng.uniform(.025,.4,len(y))
            t = np.array([0.,.7,1.14,2.])
            codes,w = track_cuts(y,t,v,e)
            scores = (codes[:,None]>np.array(CUTS))|(codes[:,None]==0)
            np.testing.assert_array_equal(scores,primal(y,t,v,e))
            for k in np.flatnonzero(codes):
                self.assertTrue(strict_exclusion(y[k],t,v[k],e,codes[k],w[k]))
            if e:
                idx = np.flatnonzero(codes==0)
                ok,q = linked(y[idx],t,v[idx],e-1.e-9)
                self.assertTrue(ok.all())
                for k,link in zip(idx,q):
                    self.assertTrue(feasible_link(y[k],t,v[k],e,link))

    def test_noisy_trajectories_retain_correct_exit(self):
        rng = np.random.default_rng(451291)
        n = 180
        changes = rng.normal(size=(n,4,2,2))
        unit = changes/np.linalg.norm(changes,axis=3,keepdims=True)
        t = np.array([0.,.35,1.,1.17,2.])
        steps = V*unit*np.diff(t)[None,:,None,None]
        z = np.concatenate([np.zeros((n,1,2,2)),steps.cumsum(axis=1)],axis=1)
        z[:,:,1] += .24
        noise = rng.normal(size=z.shape)
        x = z+.999*ERROR*noise/np.linalg.norm(noise,axis=3,keepdims=True)
        order = rng.integers(0,2,(n,5)).astype(bool)
        x[order] = x[order,::-1]
        for k in (1,2,3):
            faulty = x.copy()
            faulty[:,k] = rng.normal(size=(n,2,2))
            masks,cuts,_ = classify(faulty,t,V,ERROR)
            truth = order[:,0]^order[:,-1]
            self.assertTrue((masks[:,-1] & (1<<truth)).all())
            self.assertTrue((masks[:,1:] & ~masks[:,:-1]==0).all())

    def test_reference_decoders_and_exact_positions(self):
        x = np.random.default_rng(451292).normal(size=(80,5,2,2))*.072
        z = classify(x,OBS,V,0.)[0]
        self.assertTrue((z==z[:,:1]).all())
        np.testing.assert_array_equal([old_mask(q,V) for q in x], classify(x,OBS,V,ERROR)[0][:,0])
        np.testing.assert_array_equal(predict(x),exact_controls(x)[0])

    def test_shared_masks_prefix_and_missing_inputs(self):
        cfg = design()
        self.assertEqual(np.unique([cfg[s+'_seed'] for s in 'RB']).size,480)
        for s in 'RB':
            self.assertTrue((cfg[s+'_keep'].sum(1)==18).all())
        self.assertTrue(np.all((SELECT[1:]!=SELECT[0]).sum(1)==1))
        x = np.zeros((3,5,2,2))
        x[:,:,1,0] = .5
        past = x.copy()
        past[0,:,1,1] = np.arange(5)*.025
        self.assertAlmostEqual(history_cap(past)[0],.1)
        past[1,2] = np.nan
        x[2,1] = np.nan
        out = infer(x,past)
        self.assertTrue((out['masks'][1,1]==4).all())
        self.assertTrue((out['masks'][1,0]==1).all())
        self.assertTrue((out['forced'][1,1]==out['controls'][1,3]).all())
        self.assertTrue((out['forced'][2]==-1).all())
        reference = evaluate(x,np.nan_to_num(x),np.array([.14]*3),out)
        self.assertFalse(reference['premises'][0,1])
        self.assertTrue(reference['premises'][0,0])
        self.assertFalse(reference['premises'][2].any())

    def test_input_errors(self):
        for v,e,t in [(-1,1,self.t),(1,-1,self.t),(np.nan,0,self.t),(1,0,self.t[::-1])]:
            with self.assertRaises(ValueError):
                classify(self.x,t,v,e)
        with self.assertRaises(ValueError):
            classify(self.x[:,:4],self.t,1.,1.)


if __name__=='__main__':
    unittest.main()
