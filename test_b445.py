import json
import unittest
import torch
import numpy as np
from b445 import (StreamPolicies,Previous,derive,MAIN,MECHANISMS,run,summarize,
                  paired,measure_all,effects,report,METHODS,OLD,ANCHOR)
from b445_bank import (TEST,OUT,ALL,design,file,TIME,TIMES,P,scenario,limits,generator,order,
                       SUITES,path)
from b445_policy import views,original
from b445_filter import history,expert
from b444_bank import file as old
from b445_dev import load

torch.set_num_threads(2)


class Structure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trial = StreamPolicies()
        r = load('val')
        cls.z = r['logit'][:6].copy()
        cls.v = r['valid'][:6].copy()

    def test_future(self):
        a = self.trial.scores(self.z,self.v)
        shift = self.z.copy()
        shift[:,33:] = shift[:,33:][:,::-1]
        b = self.trial.scores(shift,self.v)
        for key in a:
            np.testing.assert_array_equal(a[key][:,:33],b[key][:,:33],err_msg=key)
        # A separate invocation with the prefix alone must produce the same decisions.
        p = self.trial.scores(self.z[:,:33],self.v[:,:33])
        for key in METHODS:
            np.testing.assert_array_equal(a[key][:,:33],p[key],err_msg=key)

    def test_memory(self):
        x = np.ones((3,5,2,4),dtype='f')
        valid = np.ones((3,5),dtype=bool)
        valid[:,1] = False
        s = history(x,valid)
        self.assertEqual(np.max(abs(s[:,0])),0.)
        np.testing.assert_allclose(s[:,1,:,:4],.4)
        np.testing.assert_allclose(s[:,1,:,4:],.065)
        np.testing.assert_array_equal(s[:,1],s[:,2])

    def test_repeat_isolation(self):
        a = derive(Previous(),old(73))
        result = self.trial.apply(a['logit'][None],a['ok'][None],0)
        other = a['logit'].copy()
        other[:,1:]=other[::-1,1:]
        altered = self.trial.apply(other[None],a['ok'][None],0)
        np.testing.assert_array_equal(result['reference_check'][0],a[ANCHOR])
        for key in result:
            np.testing.assert_array_equal(result[key][0,:,0],altered[key][0,:,0],err_msg=key)
        for k in METHODS:
            self.assertFalse((result[k][0][a['ok']]<0).any())
        np.testing.assert_array_equal(result['empty_history'][:,0],result['memory'][:,0])

    def test_reorder(self):
        vals = np.arange(128*80).reshape(128,80)
        for period in (1,16):
            view = views(vals,period)
            np.testing.assert_array_equal(original(view,period),vals)
            np.testing.assert_array_equal(np.sort(view,axis=0),vals)
            np.testing.assert_array_equal(view[:,:period],vals[:,:period])
            self.assertTrue((view[:,period]//80//32!=vals[:,period]//80//32).all())

    def test_design(self):
        self.assertEqual(len(MAIN),119)
        self.assertEqual(len(MAIN),len(set(MAIN)))
        self.assertFalse(set(MAIN)&set(MECHANISMS))
        with np.load(OUT/'design.npz') as f:
            seeds,keep = map(np.stack,zip(*(design(j) for j in ALL)))
            np.testing.assert_array_equal(f['seed'],seeds)
            np.testing.assert_array_equal(f['common'],keep)
            np.testing.assert_array_equal(f['times'],TIMES)
            self.assertTrue((keep.sum(1)==72).all())
            for name,period in [('switch1',1),('switch16',16),('stable',0)]:
                np.testing.assert_array_equal(f[name],order(period))
        with np.load(OUT/'splits.npz') as f:
            arr = np.concatenate([seeds,*[f[k] for k in f.files]])
            self.assertEqual(np.unique(arr).size,(560+256)*80)

    def test_boundaries(self):
        p = np.zeros((19,3))
        p[0] = [-.31,0,.31]
        p[1] = [-.32,.01,.30]
        p[2:5] = .12
        p[9:13] = np.array([[2.5],[.4],[.5],[.12]])
        p[13:15] = .13
        p[15:] = .025
        for i in range(4):
            p[8] = i
            z = path(np.array([0.,1.]),p,P[3])
            np.testing.assert_allclose(z[0,:,0],p[0],atol=1.e-11)
            np.testing.assert_allclose(z[1,:,0],p[1,P[3].argsort()],atol=1.e-11)

    def test_missing(self):
        valid = self.v.copy()
        valid[:,23] = False
        z = self.z.copy()
        z[:,23] += 10.
        out = self.trial.scores(z,valid)
        for key in METHODS:
            self.assertTrue((out[key][:,23]==-1).all())
        z[:,23] = z[:,23,::-1]
        revised = self.trial.scores(z,valid)
        for key in METHODS:
            np.testing.assert_array_equal(out[key],revised[key],err_msg=key)


class Recorded(unittest.TestCase):
    def test_bounds(self):
        for j in ALL:
            with np.load(file(j)) as f:
                b = f['bounds']
                self.assertTrue((b[:,0]>.12).all() and (b[:,1]<2.6).all())
                self.assertTrue((b[:,2]<21).all() and (b[:,3]>0.).all())
                i = j%80
                fn,trajectory = generator(j)
                p,y,bnd,n = fn(f['seed'][i],scenario(j))
                np.testing.assert_array_equal(f['params'][i],p)
                self.assertEqual(f['truth'][i],y)
                z = trajectory(TIME,p,P[y])
                np.testing.assert_allclose(limits(z),b[i])
                self.assertLessEqual(abs(z[...,0]).max(),.72)

    def test_counts(self):
        stats = json.loads((OUT/'results.json').read_text())
        with np.load(OUT/'stable.npz') as f:
            old_values = {k:f[k] for k in f.files}
        with np.load(OUT/'design.npz') as f:
            for key in ['seed','common']:
                np.testing.assert_array_equal(old_values[key],f[key])
        result = report(old_values)
        for k in result:
            self.assertEqual(stats[k],json.loads(json.dumps(result[k])))
        for key in ['unseen','switch16','switch1']:
            if key=='unseen':
                cur = {k:a[TEST] for k,a in old_values.items()}
            else:
                with np.load(OUT/(key+'.npz')) as f:
                    cur = {k:f[k] for k in f.files}
                changes = summarize(cur,1,True)
                changes['vs_stable'] = effects(cur,old_values)
                self.assertEqual(stats[key],json.loads(json.dumps(changes)))
            for k in ['seed','truth','common','ok',*OLD,'b444','memoryless','empty_history']:
                np.testing.assert_array_equal(cur[k],old_values[k][TEST],err_msg=k)
            mask = cur['common']
            y = cur['truth'][mask,None]
            pred = cur['memory'][mask]
            for k in stats[key]['metrics']:
                x = stats[key]['metrics'][k]
                ref = cur[k][mask]
                self.assertEqual(int((ref!=y).sum()),x['errors'])
                self.assertEqual(int((ref!=y).all(1).sum()),x['persistent'])
                self.assertEqual(int(((ref!=y)&(pred==y)).sum()),x['rescue'])
                self.assertEqual(int(((ref==y)&(pred!=y)).sum()),x['harm'])
                self.assertEqual(int((ref<0).sum()),int((~cur['ok'][mask]).sum()))

    def test_complete_replay(self):
        observations = measure_all()
        model = StreamPolicies()
        for name,period in [('stable',0),('switch1',1),('switch16',16)]:
            fresh = run(observations,model,period)
            with np.load(OUT/(name+'.npz')) as f:
                self.assertEqual(set(f.files),set(fresh))
                for k,a in fresh.items():
                    np.testing.assert_array_equal(a,f[k],err_msg=k)


if __name__=='__main__':
    unittest.main()
