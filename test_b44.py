"""Check list independence, trajectories, images, exchangeability and proposal attribution."""
import unittest
import json
from b44 import ROOT,TEST,FAMILIES,np,torch,report,Policy,source,singles
from b44_bank import design,scenario,novel,motion,TIME,TIMES,limits,optical,P
from b44_evidence import RULES,choices,evidence,FITTING,TUNING,CALIBRATING
from b44_model import values
from b422 import dp
from b423_audit import smooth
from b432_fit import restore,infer


def read(path):
    with np.load(path) as f:
        return {k:f[k] for k in f.files}


class Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.policy = Policy()
        cls.design = read(ROOT/'design.npz')
        cls.b = read(ROOT/'policy.npz')
        cls.report = json.loads((ROOT/'results.json').read_text())

    def test_isolation(self):
        seen = set()
        for n,j in FITTING+TUNING+CALIBRATING+[('b44',j) for j in TEST]:
            with np.load(source(n,j)) as f:
                self.assertFalse(seen.intersection(f['seed']))
                seen.update(f['seed'])
                if n=='b44':
                    seeds,keep = design(j)
                    self.assertEqual(int(keep.sum()),72)
                    for field,expected in [('seed',seeds),('common',keep)]:
                        np.testing.assert_array_equal(f[field],expected)
                        np.testing.assert_array_equal(self.design[field][j],expected)
                    bounds = f['bounds']
                    self.assertTrue((bounds[:,0]>.12).all() and (bounds[:,1]<2.6).all())
                    self.assertTrue((bounds[:,2]<21).all() and (bounds[:,3]>0).all())
                if n=='b44' and j in TEST:
                    for field in ('truth','seed','common'):
                        np.testing.assert_array_equal(f[field],self.b[field][j-TEST.start])
                    for p,y in zip(f['params'],f['truth']):
                        x = motion(TIMES,p,P[y])[:,:,0]
                        self.assertTrue((x[:5].argsort(1)==np.arange(3)).all())
                        self.assertTrue((x[5:10].argsort(1)==P[y]).all())
        self.assertEqual(len(seen),(36+116)*80)

    def test_pixels(self):
        for j in TEST:
            with np.load(source('b44',j)) as f:
                i = j%80
                p,y,bounds,attempt = novel(f['seed'][i],scenario(j))
                np.testing.assert_array_equal(p,f['params'][i])
                self.assertEqual(y,f['truth'][i])
                np.testing.assert_allclose(limits(motion(TIME,p,P[y])),bounds)
                obs = optical(f['seed'][i],p,y,self.design['hom'],motion)
                np.testing.assert_array_equal(obs[-2],f['frames'][i])
                np.testing.assert_allclose(obs[-1],f['restored'][i])

    def test_independent_comparators(self):
        net,m = restore()
        for j in (36,57,78,99):
            with np.load(source('b44',j)) as f:
                z = f['restored']
            pred,_ = infer(z,net,m)
            i = j-36
            for key in RULES[:8]:
                np.testing.assert_array_equal(pred[key],self.b[key][i])
            np.testing.assert_array_equal(pred['router'],self.b['b432'][i])
            np.testing.assert_array_equal(dp(z).reshape(-1,4),self.b['dp'][i])
            np.testing.assert_array_equal(dp(smooth(z)).reshape(-1,4),self.b['fitted'][i])

    def test_order_and_budget(self):
        with np.load(source('b44',82)) as f:
            c = singles(f['restored'])[:40]
        pred,aux = self.policy(c)
        self.assertEqual(c.shape,(40,12,3,2))
        # Reorder interior detections independently and remove unrelated scenes.
        v = c[::2].copy()
        v[:,10] = v[:,10,[1,2,0]]
        v[:,11] = v[:,11,[2,1,0]]
        other,h = self.policy(v)
        for k in RULES+['b432','b44']:
            np.testing.assert_array_equal(pred[k][::2],other[k])
        np.testing.assert_allclose(aux['prob'][::2],h['prob'],atol=3e-5)
        invalid = c[:2].copy()
        invalid[0,10] = np.nan
        invalid[1,11] = np.nan
        for v in self.policy(invalid)[0].values():
            np.testing.assert_array_equal(v,[-1,-1])

    def test_equivariant_scores(self):
        with np.load(source('b44',40)) as f:
            c = singles(f['restored'][:8])
        row = evidence(c)
        net = self.policy.nets['full']
        m = self.policy.config['full']
        raw = values(row['score'],net,m)
        for q in P:
            # Relabel ingress identities. Both kinds of neighbors are preserved.
            idx = ((P[None]==q[P][:,None]).all(2)).argmax(1)
            new = values(row['score'][:,idx],net,m)
            np.testing.assert_allclose(new,raw[:,idx],atol=3e-5)

    def test_masks(self):
        b = self.b
        for n in (8,10):
            allow = np.stack([b[k] for k in RULES[:n]],axis=-1)
            mask = (allow[...,None]==np.arange(6)).any(3)
            np.testing.assert_array_equal(mask[b['ok']],b[f'allow{n}'][b['ok']])
            for k in ('eight','masked','b432') if n==8 else ('b44','direct','method'):
                self.assertTrue((b[k][...,None]==allow).any(3).all())
        p = b['prob']
        np.testing.assert_allclose(p.sum(3),1.)
        ids = np.where(b['allow10'],p,-1).argmax(3)
        gain = np.take_along_axis(p,ids[...,None],3)[...,0]-b['initial_confidence']
        cut = self.policy.config['full']['cut']
        expected = np.where(gain>cut,ids,b['b432'])
        np.testing.assert_array_equal(np.where(b['ok'],expected,-1),b['b44'])

    def test_replay(self):
        b = self.b
        for i,j in enumerate(TEST):
            with np.load(source('b44',j)) as f:
                pred,aux = self.policy(singles(f['restored']))
            for k,v in {**pred,**aux}.items():
                np.testing.assert_allclose(v.reshape(b[k][i].shape),b[k][i],atol=1e-7)
        self.assertEqual(report(b,self.report['methods'],4),self.report['all'])
        for i,name in enumerate(FAMILIES):
            sl = slice(i*20,(i+1)*20)
            self.assertEqual(report({k:v[sl] for k,v in b.items()},self.report['methods']),self.report[name])
        for k,row in self.report['all']['results'].items():
            bad = (b[k]!=b['truth'][:,:,None])[b['common']]
            self.assertEqual(int(bad.sum()),row['errors'])
            self.assertEqual(int(bad.all(1).sum()),row['persistent'])
            self.assertEqual(row['saved'][0],row['rescued']-row['harmed'])
