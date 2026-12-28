"""Independent algebra and policy-boundary checks for B45.1."""
import unittest
import numpy as np
from b45_dp import solve,velocity
from b451_grid import BASE,P,STAMPS,V,A,PAIRS,TICKS,STEP,file,design
from b451_bank import sample,trajectory
from b451_policy import cost,collect,infer,decisions,RATIOS,METHODS


class Checks(unittest.TestCase):
    def test_independence(self):
        z = design()
        keys = ('train','cal','guard','T','S')
        all_seeds = np.concatenate([z[k+'_seed'].ravel() for k in keys])
        self.assertEqual(len(np.unique(all_seeds)),len(all_seeds))
        for d in 'JH':
            for key in ('seed','keep'):
                np.testing.assert_array_equal(z['T_'+key],z[d+'_'+key])
        for key,val in z.items():
            if key.endswith('_keep'):
                self.assertTrue((val.sum(1)==18).all())

    def test_motion(self):
        # Independent small development-only and arbitrary unassigned seeds.
        times = np.arange(-.23,1.6301,.001)
        for spline in (False,True):
            for k in range(12):
                p,limits,_ = sample(97000+k,spline)
                x = trajectory(p[None],spline,times)[0]
                vel = np.diff(x,axis=0)*1000
                acc = np.diff(vel,axis=0)*1000
                self.assertLess(np.linalg.norm(vel,axis=2).max(),V+1e-7)
                self.assertLess(np.linalg.norm(acc,axis=2).max(),A+1e-6)
                self.assertGreater(np.linalg.norm(x-np.roll(x,1,1),axis=2).min(),.1369)
                self.assertLess(abs(x).max(),.5766)

    def test_absolute_and_factorized(self):
        with np.load(file('train',2)) as f:
            z = f['restored']
        x = z[:,[0,1,2,3,4,5,6,7,8,9,11,14]]
        scores = cost(x,TICKS[[1,4]])[0]
        v,w = velocity(x[:,4::-1],-.04),velocity(x[:,5:10],.04)
        dt = np.tile(np.diff(np.r_[-.04,TICKS[[1,4]]*STEP,1.44]),(len(x),1))
        for r,rat in enumerate(RATIOS):
            scale = np.sqrt([1,rat])
            dp = solve(*(x[:,i]*scale for i in (4,10,11,5)),v*scale,w*scale,dt,.04)
            np.testing.assert_array_equal(dp['dp'],P[scores[:,:,r].argmin(1)])

    def test_branch_isolation(self):
        with np.load(file('train',0)) as f,np.load(BASE/'frozen.npz') as cfg:
            x = f['restored']
            original = infer(collect(x),cfg)
            # Simultaneously corrupt all late frames, keeping the other side intact.
            x[:,[13,14,15,19,20,21]] = np.random.default_rng(0).normal(size=(len(x),6,3,2))
            new = infer(collect(x),cfg)
            for m in METHODS:
                np.testing.assert_allclose(new[m][:,:,:4],original[m][:,:,:4])
                ok = original[m][:,:,1:4]<=cfg[m+'_single']
                union = decisions(new,m,cfg)['union']
                self.assertTrue((union|~ok[:,:,PAIRS[:,0]]).all())

    def test_missing(self):
        with np.load(file('train',1)) as f,np.load(BASE/'frozen.npz') as cfg:
            x = f['restored']
            x[0,11] = np.nan
            score = infer(collect(x),cfg)
            self.assertFalse(score['valid'][0,0,7])
            for m in METHODS:
                for name in ('union','joint'):
                    self.assertTrue(decisions(score,m,cfg)[name][0,0,0].all())

    def test_translation(self):
        with np.load(file('train',3)) as f:
            a = f['restored'][:,:12]
        d,p,_,_ = cost(a,[4,5])
        b = a.copy()
        b[:,10:] += np.random.default_rng(56).normal(size=(len(a),2,1,2))
        e,q,_,_ = cost(b,[4,5])
        np.testing.assert_allclose(p,q,atol=1e-10)
        # Squared acceleration differences, but not their log ratios, cancel common translations.
        np.testing.assert_allclose(d-d[:,:1],e-e[:,:1],atol=1.e-9)

    def test_order_statistics(self):
        for file_ in ['calibration.npz','guard_cal.npz']:
            with np.load(BASE/file_) as f:
                for k in f.files:
                    v = f[k]
                    self.assertEqual(len(v),200)
                    self.assertLessEqual((v>np.sort(v)[190]).sum(),9)


if __name__=='__main__':
    unittest.main()
