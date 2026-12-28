"""Tests with synthetic fixtures outside all B45.13 splits."""
import unittest
import numpy as np
from b4513_grid import (A,D,ERROR,V,OMEGA,SLEW,TIMES,design,SPLITS,KEYS,CASES)
from b4513_bank import bounds,carrier,centers,location,sample,unit
from b4513_data import block,labels,available
from b4513_motion import (analyze, candidates,lower_rate,link_radius,screen,exit_mask,
                          prefix_order,radial_checks,rotation,turn_check,direction_check)
from b4513_rank import choose,cost,fit_ranker,comparisons,GRID


def fixture(law,n=8):
    hom = design()['hom']
    rows = [carrier(111021001+100*'RBUXS'.index(law)+j,law,hom) for j in range(n)]
    return dict(keep=np.ones(n,bool),**{k:np.stack([row[k] for row in rows]) for k in rows[0]})


class PhysicsTest(unittest.TestCase):
    def test_disjoint_design(self):
        d = design()
        seen = set()
        for s,law in KEYS:
            seed,mask = d[s+'_'+law+'_seed'],d[s+'_'+law+'_keep']
            self.assertEqual(len(seed),SPLITS[s][law]*20)
            self.assertTrue((mask.reshape(-1,20).sum(1)==(18 if s=='test' else 20)).all())
            self.assertFalse(set(seed)&seen)
            seen.update(seed)
        self.assertEqual(len(seen),4560)

    def test_continuous_envelopes(self):
        ts = np.linspace(-1.03,2.03,3061)
        for law in 'RBUXS':
            for seed in range(111021800,111021816):
                p = sample(seed,law)
                bound = bounds(p,law)
                y = location(p,law,ts)
                rel = y[:,0]-y[:,1]
                angle = np.unwrap(np.arctan2(rel[:,1],rel[:,0]))
                rate = np.diff(angle)*1000
                speed = np.diff(y,axis=0)*1000
                accel = np.linalg.norm(np.diff(speed,axis=0)*1000,axis=2)
                self.assertLessEqual(np.linalg.norm(speed,axis=2).max(),bound[0]+1.e-10)
                self.assertGreaterEqual(np.linalg.norm(rel,axis=1).min(),bound[1]-1.e-12)
                self.assertLessEqual(accel.max(),bound[2]+1.e-8)
                self.assertLessEqual(abs(rate).max(),bound[3]+1.e-8)
                self.assertLessEqual(abs(np.diff(rate)*1000).max(),bound[4]+1.e-8)
                self.assertEqual(accel.max()>A,law=='S')
                self.assertEqual(abs(np.diff(rate)*1000).max()>SLEW,law=='S')

    def test_connector_bound_near_tangency(self):
        rng = np.random.default_rng(800171)
        z = rng.normal(size=(500,2))
        q = z/np.linalg.norm(z,axis=1)[:,None]*rng.uniform(D,.5,(500,1))
        y = q+unit(rng.uniform(-np.pi,np.pi,len(q)))*2*ERROR
        rho = link_radius(np.linalg.norm(y,axis=1))
        for f in np.linspace(0,1,51):
            self.assertTrue((np.linalg.norm(y*f+(1-f)*q,axis=1)>=rho-1.e-12).all())

    def test_chord_short_but_disks_cannot_cross(self):
        t = np.array([0.,1.,1.25,1.5,1.75,2.,2.25,2.50])
        z = np.zeros((1,8,2))
        z[:,:,0] = .18
        z[:,0,0] = -.18
        self.assertLess(.18,V+2*ERROR)
        self.assertTrue(radial_checks(z,t)[0][0])
        z[:,0,0] = .18
        self.assertFalse(radial_checks(z,t)[0][0])

    def test_saturated_turn_envelope(self):
        for h in [.25,.5,.75,1.,2.,3.]:
            v = np.linspace(-OMEGA,OMEGA,101)
            f = v*h+.5*SLEW*h*h-np.maximum(0,v+SLEW*h-OMEGA)**2/(2*SLEW)
            recovered = lower_rate(f,h)
            self.assertTrue((recovered<=v+1.e-8).all())
            np.testing.assert_allclose(recovered,v,atol=1.e-4,rtol=0)

    def test_direction_continuous_through_stop_and_shock(self):
        t = np.delete(TIMES,5)
        v = .14
        x = np.zeros((2,len(t),2,2))
        x[:,:,:,1] = [-.12,.12]
        x[0,:,:,0] = (v*t)[:,None]
        x[1,:,:,0] = (v*abs(t))[:,None]
        self.assertFalse(direction_check(x,t)[0])
        # Angular slew can reject an abrupt reversal while allowing steady motion.
        angles = np.stack([1.65*t,1.65*abs(t)])
        z = .19*unit(angles)
        # The localization allowance still covers this near-boundary reversal.
        np.testing.assert_array_equal(turn_check(z,t,rotation(z)),[False,False])
        z = .188*unit(np.stack([1.69*t,1.69*abs(t)]))
        np.testing.assert_array_equal(turn_check(z,t,rotation(z)),[False,True])

    def test_valid_references_survive_with_adversarial_errors(self):
        rng = np.random.default_rng(451399)
        for law in 'RBUX':
            for skip in (5,6,7):
                t = np.delete(TIMES,skip)
                clean = np.stack([location(sample(111000000+j,law),law,t) for j in range(120)])
                error = unit(rng.uniform(-np.pi,np.pi,clean.shape[:-1]))*ERROR
                flags,features = analyze(clean+error,t)
                self.assertTrue(np.isfinite(features).all())
                self.assertTrue((flags==0).all(),(law,skip,np.unique(flags)))

    def test_translation_rotation_and_mirror(self):
        t = np.delete(TIMES,6)
        y = np.stack([location(sample(seed,'U'),'U',t) for seed in range(40)])
        a,c = analyze(y,t)
        b,d = analyze((y[:,:,::-1,::-1]+np.array([1.,2.]))@np.array([[.6,-.8],[.8,.6]]),t)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(c,d,atol=1.e-10,rtol=1.e-10)

    def test_pixel_merge_fallback_has_no_history(self):
        r = carrier(111021411,'S',design()['hom'])
        self.assertTrue(r['split'][8])
        rev,valid,split = centers(r['frames'][::-1],r['hom'])
        np.testing.assert_allclose(rev[::-1],r['restored'])
        self.assertTrue(np.isfinite(rev).all())
        self.assertFalse(valid[::-1][8].any())

    def test_inputs_and_uncertainty(self):
        x = np.zeros((3,9,2,2))
        x[:,:,1,0] = .24
        x[1,2] = np.nan
        x[2,6] = np.nan
        z = screen(x)
        np.testing.assert_array_equal(available(z),[True,False,False])
        m = exit_mask(candidates(z['cuts'],'full'),available(z))
        np.testing.assert_array_equal(m,[1,4,4])
        self.assertEqual(z['controls'][1,3],0)
        self.assertEqual(z['controls'][2,3],-1)
        self.assertFalse(prefix_order(np.zeros((1,5,2,2)))[1][0])
        with self.assertRaises(ValueError):
            screen(x[:,1:])

    def test_blind_inputs_and_supervised_fit(self):
        f = fixture('R',20)
        a = block(f)
        b = block(dict(f,actual=f['actual'][:,:,::-1],seed=f['seed']+1,keep=~f['keep']))
        for field in ('cuts','features','controls','truth','intended'):
            np.testing.assert_array_equal(a[field],b[field])
        self.assertTrue(a['intended'].any(1).all())
        self.assertFalse((a['intended']&(a['cuts']!=0)).any())
        _,w,n = comparisons(a)
        self.assertAlmostEqual(w.sum(),1.)
        self.assertGreater(n,0)
        model = fit_ranker(a)
        self.assertLess(model['gradient_max'],1.e-7)

    def test_ties_and_missing_candidates(self):
        x = np.zeros((3,24,16))
        ok = np.zeros((3,24),bool)
        ok[0,[3,6,8]] = True
        ok[1,[3,9]] = True
        np.testing.assert_array_equal(choose(cost(x,GRID[0]),ok),[6,3,-1])


if __name__=='__main__':
    unittest.main()
