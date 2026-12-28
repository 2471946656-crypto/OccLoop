import json
import unittest
import numpy as np
import torch

from b44_bank import TIME,P,limits
from b445_bank import file as historical
from b446 import (AxisPolicies,measure_all,run,content,mechanism,cluster,ALL_METHODS,BASE,
                  SCORE,PRIMARY,TEST,ALL,OUT,file,scenario,LABELS)
from b446_bank import generator,rotation,design,path,NEW,sample
from b446_dev import axis_dp
from b446_features import moments,prepare,decide,symmetric,trace
from b446_policy import insert,arrange,GRID
from b446_model import CFG


class Structure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.trial = AxisPolicies()
        rng = np.random.default_rng(55229)
        cls.z = rng.normal(size=(4,19,6,17))
        cls.mom = rng.normal(size=(4,19,16)).astype('f')
        cls.valid = np.ones((4,19),bool)

    def test_design(self):
        with np.load(OUT/'design.npz') as f,np.load(OUT/'splits.npz') as old:
            seeds,keep = map(np.stack,zip(*(design(j) for j in ALL)))
            np.testing.assert_array_equal(seeds,f['seed'])
            np.testing.assert_array_equal(keep,f['common'])
            self.assertEqual(len(np.unique(seeds)),128*80)
            self.assertTrue((keep.sum(1)==72).all())
            self.assertFalse(np.intersect1d(seeds,np.concatenate([old[k] for k in old.files])).size)
            self.assertEqual(len(PRIMARY),144)
            self.assertEqual(len(ALL_METHODS),len(set(ALL_METHODS)))
            self.assertIn('linear_pair',ALL_METHODS)
            self.assertIn('linear',ALL_METHODS)
            self.assertEqual(CFG['components'][-1],BASE)

    def test_historical_pipeline(self):
        from b446 import Previous,measure,summarize
        one = measure(Previous(),historical(97))
        d = self.trial.apply(one['z'][None],one['mom'][None],one['ok'][None])
        np.testing.assert_array_equal(d.pop('check_dp')[0],one[BASE])
        np.testing.assert_array_equal(d.pop('check_ref')[0],one['prior_pool'])
        d.update({k:v[None] for k,v in one.items() if k not in ['z','mom']})
        s = summarize(d,1)
        self.assertEqual(len(s['metrics']),len(ALL_METHODS))
        self.assertEqual(s['trials'],288)

    def test_motion(self):
        for i,name in enumerate(NEW):
            for seed in [83000100,83000152]:
                params,label,_,_ = sample(seed,name)
                a,b,v,w = params[:4]
                j = P[label].argsort()
                z = path([-.1,0,1,1.1],params,P[label])
                np.testing.assert_allclose(z[:,:,0],np.stack([a-.1*v,a,b[j],b[j]+.1*w[j]]))
                np.testing.assert_allclose(z[:,:,1],np.array([-.6,-.5,.5,.6])[:,None]*.59*np.ones((1,3)))
                self.assertEqual(int(params[8,0]),i)

    def test_swap_and_tie(self):
        p,q = np.random.default_rng(44).uniform(size=(2,4,6,3))
        np.testing.assert_array_equal(symmetric(p,q),symmetric(q,p)[...,::-1])
        gain = np.zeros((3,6))
        gain[1,1] = gain[2,5] = .2
        anchor = np.array([1,3,0])
        allow = np.ones(gain.shape,bool)
        allow[1,1] = False
        np.testing.assert_array_equal(decide(gain,allow,anchor),[1,3,5])

    def test_moments_and_axis(self):
        with np.load(historical(97)) as f:
            c = f['restored'][:,:12]
        other = c.copy()
        other[:,10] = c[:,10,[2,0,1]]
        other[:,11] = c[:,11,[2,1,0]]
        np.testing.assert_allclose(moments(other),moments(c),atol=1.e-7)
        np.testing.assert_allclose(axis_dp(other),axis_dp(c),atol=1.e-10)
        with np.load(OUT.parent/'history/stable.npz') as f:
            np.testing.assert_array_equal(axis_dp(other).argmax(1),f['anisodp'][97,:,0])

    def test_no_future_and_independent_draws(self):
        a = self.trial.scores(self.z,self.mom,self.valid)
        z,values = self.z.copy(),self.mom.copy()
        z[0,12:] *= -3
        values[0,12:] += .4
        b = self.trial.scores(z,values,self.valid)
        for k in a:
            np.testing.assert_array_equal(a[k][1:],b[k][1:],err_msg=k)
            np.testing.assert_array_equal(a[k][0,:12],b[k][0,:12],err_msg=k)

    def test_ignored_missing(self):
        valid = self.valid.copy()
        valid[:,5] = False
        z,m = self.z.copy(),self.mom.copy()
        p = self.trial.scores(z,m,valid)
        z[:,5] *= 10
        m[:,5] += 4
        q = self.trial.scores(z,m,valid)
        for key in set(ALL_METHODS)&set(p):
            self.assertTrue((p[key][:,5]==-1).all())
            np.testing.assert_array_equal(p[key],q[key])
        past = trace(m,valid)
        np.testing.assert_array_equal(past[:,5],past[:,6])

    def test_insert16_and_coverage(self):
        a = self.trial.scores(self.z,self.mom,self.valid)
        old,w = insert(self.z[...,:16],self.valid,self.trial.original,False)
        np.testing.assert_array_equal(old['inserted'],a['b445'])
        np.testing.assert_array_equal(old['physical17'],a['check_ref'])
        np.testing.assert_allclose(w.sum(2),1.)
        self.assertTrue((a['offers16']<=a['offers']).all())
        np.testing.assert_allclose(a['outcomes'].sum(-1),1.,atol=1.e-6)

    def test_rotation_and_clusters(self):
        rng = np.random.default_rng(66323)
        x = rng.normal(size=(96,80,4,2))
        np.testing.assert_array_equal(arrange(arrange(x),True),x)
        order = rotation()
        self.assertTrue((order[:,1:]//24!=order[:,:-1]//24).all())
        np.testing.assert_allclose(cluster(arrange(x),True),cluster(x,True),atol=1.e-9)

    def test_class_permutation(self):
        p = np.array([1,0,4,3,2,5])
        original = self.trial.scores(self.z,self.mom,self.valid)
        renamed = self.trial.scores(self.z[:,:,p],self.mom,self.valid)
        for k in set(ALL_METHODS)&set(original):
            np.testing.assert_array_equal(original[k],p[renamed[k]],err_msg=k)


class Recorded(unittest.TestCase):
    def test_shards(self):
        with np.load(OUT/'design.npz') as f:
            seeds,mask = f['seed'],f['common']
        for j in ALL:
            with np.load(file(j)) as f:
                np.testing.assert_array_equal(seeds[j],f['seed'])
                np.testing.assert_array_equal(mask[j],f['common'])
                bounds = f['bounds']
                self.assertTrue((bounds[:,0]>.12).all() and (bounds[:,1]<2.6).all())
                self.assertTrue((bounds[:,2]<21).all() and (bounds[:,3]>0).all())
                generate,trajectory = generator(j)
                i = (j*17+4)%80
                p,y,bnd,att = generate(seeds[j,i],scenario(j))
                np.testing.assert_array_equal(p,f['params'][i])
                self.assertEqual(y,f['truth'][i])
                z = trajectory(TIME,p,P[y])
                self.assertLessEqual(abs(z[...,0]).max(),.72)
                np.testing.assert_allclose(limits(z),bounds[i])

    def test_stats(self):
        with np.load(OUT/'stable.npz') as f,np.load(OUT/'switched.npz') as g:
            b = {k:f[k] for k in f.files}
            s = {k:g[k] for k in g.files}
        report = json.loads((OUT/'results.json').read_text())
        self.assertEqual(report,json.loads(json.dumps(content(b,s))))
        with np.load(OUT/'design.npz') as f:
            for k in ['seed','common']:
                np.testing.assert_array_equal(f[k],b[k])
        for tag,r in [('new',{k:v[TEST] for k,v in b.items()}),('switched',s)]:
            true = r['truth'][r['common'],None]
            final = r[SCORE][r['common']]
            for k in ALL_METHODS:
                values = report[tag]['metrics'][k]
                votes = r[k][r['common']]
                self.assertEqual(int((votes!=true).sum()),values['errors'])
                self.assertEqual(int((votes!=true).all(1).sum()),values['persistent'])
                self.assertEqual(int(((votes!=true)&(final==true)).sum()),values['rescue'])
                self.assertEqual(int(((votes==true)&(final!=true)).sum()),values['harm'])
                self.assertEqual(int((votes<0).sum()),report[tag]['missing'])
            mechanism = report[tag]['mechanism']
            result = report[tag]['metrics'][BASE]
            self.assertEqual(mechanism['switched'],sum(result[k] for k in ['rescue','harm','wrong_to_wrong']))
            self.assertEqual(mechanism['anchor_errors_recoverable'],result['errors']-
                             mechanism['n17_all_wrong']-report[tag]['missing'])

    def test_full_replay(self):
        torch.set_num_threads(2)
        model = AxisPolicies()
        data = measure_all()
        for name,change in [('stable',False),('switched',True)]:
            predicted = run(data,model,change)
            with np.load(OUT/(name+'.npz')) as f:
                self.assertEqual(set(predicted),set(f.files))
                for k,v in predicted.items():
                    np.testing.assert_array_equal(v,f[k],err_msg=k)


if __name__=='__main__':
    unittest.main()
