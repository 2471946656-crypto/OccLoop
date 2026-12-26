import unittest
import numpy as np
from cell import forward, loss_grad, init, batch
from scenes import clip
from tracker import Tracker, proposals


class TestOccLoop(unittest.TestCase):
    def test_recurrent_gradient(self):
        rng = np.random.default_rng(9)
        w = [a.astype(float) for a in init()]
        x,y = batch(rng,12)
        x = x.astype(float)
        loss,grads = loss_grad(w,x,y,3)
        self.assertTrue(np.isfinite(loss))
        for p,g in zip(w,grads):
            d = rng.normal(size=p.shape)
            delta = 1e-5*d
            old = p.copy()
            p[:] = old+delta
            plus = loss_grad(w,x,y,3)[0]
            p[:] = old-delta
            minus = loss_grad(w,x,y,3)[0]
            p[:] = old
            self.assertAlmostEqual((plus-minus)/2e-5, (d*g).sum(),places=6)

    def test_order(self):
        x = np.random.default_rng(0).normal(size=(1,4,6))
        p = forward(init(),x,3)[0]
        q = forward(init(),x[:,::-1],3)[0]
        np.testing.assert_allclose(p,q[:,::-1])

    def test_pair(self):
        for (a,x,h),(b,y,g) in zip(clip(15),clip(15,False),strict=True):
            self.assertEqual(h,g)
            np.testing.assert_array_equal(x,y)
            if not h:
                self.assertTrue(any(np.linalg.norm(q.pos-x)<.01 for q in proposals(a)))

    def test_empty(self):
        im,pt,_ = next(clip(7))
        model = Tracker(init(),proposals(im)[0])
        self.assertIsNone(model.step([],1))
        self.assertEqual(model.last,0)
        np.testing.assert_array_equal(model.pos,pt)


if __name__ == "__main__":
    unittest.main()
