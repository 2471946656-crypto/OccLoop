import unittest
from b14 import *


class Counterfactual(unittest.TestCase):
    def test_future(self):
        with np.load(ROOT/'net3.npz') as f:
            w = list(f.values())
        for s in (130000,134000):
            z,log = observe(s,'rnn')
            a = trace(z,w)[0]
            z[:,19:] = 0
            b = trace(z,w)[0]
            np.testing.assert_array_equal(a[:,:19],b[:,:19])
            self.assertTrue((log['release'].reshape(-1,10).sum(1)==8).all())
            self.assertTrue((log['query'].reshape(-1,10).sum(1)==5).all())
            with np.load(ROOT/f'{s}.npz') as f:
                y = (f['truth'][:,None]==P).all(2).argmax(1).reshape(-1,40)
            with np.load(ROOT/f'order{s}.npz') as f:
                mask = f['mode']!=0
            errors = (a[1::2,:,0]!=y)&log['release'][1::2]
            self.assertEqual(int(errors[mask].sum()),json.loads((ROOT/f'{s}.json').read_text())['cf3']['multi']['changed'])
            with (ROOT/f'{s}.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['method']=='cf3']
            for i,name in enumerate(['pred','action','hold','write','clear']):
                np.testing.assert_allclose([float(r[name]) for r in rows],a[:,:,i].ravel(),atol=1e-7)

    def test_interventions(self):
        e = np.eye(6)[:1]
        c = np.eye(6)[1:2]*10
        opts = choices(c,e)
        np.testing.assert_allclose(opts[:,0],c)
        np.testing.assert_allclose(opts[:,1],.9*c+e)
        np.testing.assert_allclose(opts[:,2],e)
        self.assertEqual(rollout(opts,[e]).argmax(),2)
        self.assertEqual(rollout(opts,[c/10]).argmax(),0)
