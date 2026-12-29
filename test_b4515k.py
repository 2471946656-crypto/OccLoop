"""Engineering fixtures only. Do not use an evaluation seed or read a held-out label."""
import unittest
import numpy as np
import b4515k_bank as bank
import b4515k_spec as spec
import b4515k_policy as policy
import b4515k_score as score
from b4515h_score import image_rows

same=np.testing.assert_array_equal
close=np.testing.assert_allclose


def synthetic():
    rng=np.random.default_rng(1093)
    d=rng.normal(0,.003,(640,5,16))
    d[320:,:4]=d[:320,:4]
    d[320:,4]+=.006
    return dict(diff=d,b=np.ones(640),lag=np.full((640,5),.008),meter=np.ones(640))


class Estimators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=synthetic()
        cls.fit=policy.fit(cls.x)
        cls.legacy=bank.old_fit(bank.KNOWN)
        cls.cut=bank.legacy()['thresholds']['aligned_fit']['cut']

    def test_order(self):
        self.assertEqual(len(spec.TESTS),88)
        self.assertEqual(len(set(spec.CHOICES)),19)
        self.assertEqual(len(spec.CONDITIONS),16)
        self.assertEqual(len(spec.GROUP),7)
        self.assertEqual(spec.TESTS[0],('FD','C','mix',spec.DP,'C','fisher16',spec.DP))

    def test_missing_or_forbidden(self):
        for extra in (dict(beta=0.),dict(state='C'),dict(keep=True),dict(truth=1)):
            with self.assertRaises(ValueError):
                policy.evidence({**self.x,**extra})
        with self.assertRaises(ValueError):
            policy.evidence({**self.x,'diff':np.zeros((640,9,16))})
        with self.assertRaises(ValueError):
            policy.evidence({**self.x,'b':np.full(640,np.nan)})

    def test_weights_have_unit_response(self):
        x=synthetic()
        w=np.array(self.fit['weights'])
        self.assertAlmostEqual(w.sum(),1.,places=12)
        x['diff'][:,:4]=.008-.005
        beta=policy.evidence(x)[1].mean(1)@w
        close(beta,-.005,atol=1.e-12)
        x['diff'][:,4]=10.
        close(policy.evidence(x)[1].mean(1)@w,-.005,atol=1.e-12)

    def test_different_development_phases(self):
        obs=synthetic()
        obs['diff'][320:,:4,0]+=.007
        a=np.array(policy.fit(obs)['weights'])
        for key,v in obs.items():
            obs[key]=np.roll(v,320,axis=0)
        b=np.array(policy.fit(obs)['weights'])
        close(a,b,rtol=0,atol=1.e-10)
        self.assertGreater(abs(a[0]-self.fit['weights'][0]),1.e-5)
        early=bank.DEVELOPMENT/'dev'/'prefix_00.npz'
        with np.load(early) as f:
            g=f['gray']
            self.assertTrue((g[0,:,:4]!=g[1,:,:4]).any((1,2,3,4)).all())

    def test_marginals_against_direct_inverse(self):
        for p in [16,17]:
            a=np.array([90.,-140.,.03])
            x=np.random.default_rng(9001).normal(0,.4,(3,p))
            mu=np.asarray(self.fit['average'])[:,:p]
            cov=np.array(self.fit['covariance'])[:p,:p]
            got=policy.marginal(x,a,self.fit)
            one=policy.marginal(x,a,self.fit,linear=True)
            for i,row in enumerate(x):
                u=np.array([[v]*16+[s] for s,v in spec.STATES.values()])[:,:p]
                matrices=cov+(.006*a[i])**2*(u[:,:,None]*u[:,None])
                mean_cov=np.average(matrices,axis=0,weights=spec.WEIGHT)
                for j,res in enumerate(row-mu):
                    for k,M in enumerate(matrices):
                        dist=res@np.linalg.solve(M,res)
                        d=np.linalg.slogdet(M)[1]-np.linalg.slogdet(cov)[1]
                        self.assertAlmostEqual(got[i,j,k],-.5*(dist+d),places=8)
                    self.assertAlmostEqual(one[i,j],-.5*res@np.linalg.solve(mean_cov,res),places=8)

    def test_posterior(self):
        x=np.zeros((7,2,4))
        x[:,1]=np.log(3)
        z,p=policy.posterior(x,spec.WEIGHT)
        close(z,np.log(3))
        close(p,np.tile(spec.WEIGHT,(7,1)))
        x[:,0]=1.e6
        z,p=policy.posterior(x,[.5,.5,0,0])
        self.assertTrue(np.isfinite(z).all())
        close(p[:,2:],0)
        close(p[:,:2],.5)

    def test_correction_before_clipping(self):
        x=synthetic()
        x['diff'][:,4]=.021
        a=policy.previous(x,np.ones(640),.008,self.legacy)
        x['diff'][:,4]=.013
        b=policy.previous(x,np.ones(640),0,self.legacy)
        close(a,b,atol=1.e-12)

    def test_single_history_isolation(self):
        def run(obs):
            return policy.schedule(obs,self.fit,self.legacy,self.cut)
        batch=run(self.x)
        for row in [0,120,430,639]:
            single=run({k:v[row:row+1] for k,v in self.x.items()})
            for key,y in single.items():
                close(y[0],batch[key][row],atol=1.e-10,rtol=0)
        self.assertEqual(batch['choices'].shape,(640,16))
        self.assertTrue(np.isin(batch['choices'][:,3:],[1,2]).all())

    def test_statistics(self):
        self.assertAlmostEqual(score.upper(0,720),1-(.05/48)**(1/720))
        self.assertGreater(score.upper(1,720),.01)
        self.assertEqual(score.auc(np.arange(7),np.arange(7)),.5)
        self.assertEqual(score.auc(np.arange(7)+12,np.arange(7)),1.)
        k=np.ones(720,dtype=int)
        self.assertTrue(score.compare(k,4,0)['passed'])
        self.assertTrue(score.compare(-k,4,0)['worse'])
        self.assertFalse(score.compare(0*k,4,0)['passed'])


class Sensor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g=bank.checked()
        cls.seeds=np.array([9981301,9981302])
        assert not np.intersect1d(cls.g['seed'],cls.seeds).size
        cls.beta=np.array([.005,-.0075])
        cls.d=bank.render(cls.seeds,'F',cls.g['hom'],cls.beta)
        cls.weights=bank.params()
        cls.locked=(policy.fit(synthetic()),bank.old_fit(bank.KNOWN),
                    bank.legacy()['thresholds']['aligned_fit']['cut'])

    def test_rotation(self):
        h=np.tile(np.eye(3),(2,1,1))
        v=bank.rotate(h,-.005)
        close(v@v.transpose(0,2,1),h,atol=1.e-12)
        close(np.arctan2(v[:,1,0],v[:,0,0]),[-.0025,.0025])

    def test_only_actual_pixels_change(self):
        d=self.d
        a={k:bank.camera(d,k) for k in spec.STATES}
        for b in a.values():
            self.assertEqual(set(b),set(bank.PIXELS))
            same(b['hom'],d['hom'])
            same(b['polarity'],d['polarity'])
        z={k:image_rows(v) for k,v in a.items()}
        for k,(t,u) in spec.STATES.items():
            same(z[k][:,:,:4],z['CS'[t]][:,:,:4])
            same(z[k][:,:,4:],z['CS'[u]][:,:,4:])
            same(z[k][:,0,:5],z[k][:,1,:5])
        self.assertTrue((z['C']!=z['S']).any((-1,-2)).all())

    def test_no_future_to_clock(self):
        d=bank.camera(self.d,'S')
        f=bank.predict(d,self.weights,self.locked)
        img=image_rows(d)
        img[:,:,5:]=img[:,:,5:][:,:,::-1].copy()
        gray,meta=bank.simulator.extract({**d,**bank.pack(img.reshape(*img.shape[:-1],120,160))})
        obs=policy.instrument(gray,meta,self.weights[2][0]['meter'])
        check=policy.schedule(obs,*self.locked)
        for k,x in check.items():
            same(f[k],x)
        with self.assertRaises(ValueError):
            bank.predict({**d,'beta':self.beta},self.weights,self.locked)

    def test_paired_invariance(self):
        early=bank.camera(self.d,'J')
        late=bank.camera(bank.render(self.seeds,'D',self.g['hom'],self.beta),'J')
        g=bank.predict(early,self.weights,self.locked)
        h=bank.predict(late,self.weights,self.locked)
        same(g['diff'][:,:4],h['diff'][:,:4])
        same(g['offset'],h['offset'])
        self.assertTrue((g['diff'][:,4]!=h['diff'][:,4]).any(1).all())


    def test_scoring_interfaces(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        g=dict(seed=self.seeds,beta=self.beta,keep=np.ones(2,dtype=bool))
        with TemporaryDirectory() as td, patch.object(score,'N',2),patch.object(score,'SHARD',2), \
                patch.object(score,'bank',lambda k,j:Path(td)/(k+str(j)+'.npz')):
            late=bank.render(self.seeds,'D',self.g['hom'],self.beta)
            for law,src in [('F',self.d),('D',late)]:
                np.savez_compressed(score.bank(law,0),keep=g['keep'],**src)
            records={}
            pool={}
            for law,src in [('F',self.d),('D',late)]:
                arm=spec.useful(law)
                for state in spec.STATES:
                    key=law+state
                    pred=bank.predict(bank.camera(src,state),self.weights,self.locked)
                    y=score.labels(law,state,pred,g)
                    y['diagnostic']=score.diagnostics(pred,g,state,arm,self.locked[1])
                    info,count=score.assess(pred,y,arm,g)
                    json.dumps(info,allow_nan=False)
                    self.assertEqual(count.shape,(2,19,111,2))
                    self.assertTrue((count[:,0]==1).all())
                    records[key]=records[law+'T'+state]=count
                    pool[key]=(pred['margins'][:,-4:],pred['state_prob'],pred['offset'])
            metrics=score.measures(pool,g['keep'],spec.PAIRS['FD'],g)
            self.assertTrue(0<=metrics['change_auc']<=1)
            json.dumps(metrics,allow_nan=False)
            for i in [0,7,8,16,69,70,74,79,87]:
                row=score.paired(records,g['keep'],i)
                self.assertIn(row['n'],[8,16,32])
                json.dumps(row,allow_nan=False)


if __name__=='__main__':
    unittest.main()
