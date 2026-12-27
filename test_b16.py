import unittest
from b16_eval import *
from b161 import glare


class MovingVision(unittest.TestCase):
    def test_geometry(self):
        with np.load(ROOT/'161000.npz') as f:
            frames = f['frames'][:12]
            cal,corners = f['cal'],f['corners']
        from b16 import sample
        x,c,v = sample(frames,cal,corners)
        self.assertTrue(v.all())
        self.assertGreater(c[:,:,0,0].std(0).min(),3)
        frames[:,2:] = 0
        alt,_,_ = sample(frames,cal,corners)
        np.testing.assert_array_equal(x[:,0],alt[:,0])
        w = weights('select')
        m = encode(w,invariant(x)[:,0],1)[0]
        np.testing.assert_allclose(m,encode(w,invariant(alt)[:,0],1)[0])

    def test_replay(self):
        from b16 import sample
        for s in [162000,163000,164000]:
            with np.load(ROOT/f'{s}.npz') as f:
                frames = f['frames']
                self.assertTrue((frames[:,2:4]==frames[:1,2:4]).all())
                y = (f['truth'][:,None]==P).all(2).argmax(1)
                x,c,v = sample(frames[:10],f['cal'],f['corners'])
                if s==164000:
                    glare(frames,s)
                    a,b,z = sample(frames[:10],f['cal'],f['corners'],True)
                    with np.load(ROOT/'checked.npz') as chk:
                        np.testing.assert_allclose(b,chk['centers'][:10])
            with np.load(ROOT/f'memory{s}.npz') as f:
                np.testing.assert_allclose(f['centers'][:10],c)
                np.testing.assert_allclose(f['write'].sum(-1),1,atol=1e-6)
                ok = f['valid']&(f['error'].max((1,2))<=5)
            with (ROOT/f'{s}.csv').open() as f:
                rows = list(csv.DictReader(f))
            stats = json.loads((ROOT/f'{s}.json').read_text())
            np.testing.assert_array_equal(predict(invariant(x),weights('select'))[0],
                [int(r['network']) for r in rows[:10]])
            for k in ['network','classic','uniform','no_write','no_read']:
                bad = np.array([int(r[k]) for r in rows])!=y
                self.assertEqual(int((bad|~ok).sum()),stats[k]['errors'])
