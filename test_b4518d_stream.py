"""Streaming invariants with label-free example packets."""
import unittest
import numpy as np
from b4518_core import ROOT, load, same
from b45.timing.dual.observer import Observer, replay

HERE = ROOT/'dual'


class Live(unittest.TestCase):
    def sample(self, name):
        d = load(HERE/(name+'.npz'))
        batch = list(zip(d['gray'], d['width'], d['polarity'], d['times'], strict=True))
        return Observer(d['hom']), batch

    def test_pure_observation(self):
        for f in ('sync', 'split0', 'split1'):
            observer, batch = self.sample(f)
            self.assertEqual(len(batch), 9)
            outputs = [observer.push(*pair) for pair in batch]
            self.assertEqual(outputs[5]['clock'], '014')
            self.assertIsNone(observer.expected_seconds)
            self.assertEqual(outputs[-1].resolve(0), outputs[-1].resolve(1))
            self.assertEqual(set(outputs[-1].picks), {'H', 'K', 'J'})
            with self.assertRaises(ValueError):
                outputs[-1].resolve(-1)
            with self.assertRaises(RuntimeError):
                observer.push(*batch[-1])

    def test_retries_do_not_change_state(self):
        obs, batch = self.sample('split0')
        for j, item in enumerate(batch):
            image, w, p, t = item
            buffers = [obs._eye, obs._memory, obs._center, obs._history, obs._rate]
            for wrong in [(np.zeros_like(image), w, p, t), (image, w, p, t+.125),
                          (image, w, 3, t), (image[:, :, :10], w, p, t)]:
                before = [x.tobytes() for x in buffers]
                with self.assertRaises(ValueError):
                    obs.push(*wrong)
                self.assertEqual(obs.expected_seconds, t)
                self.assertEqual(obs._count, j)
                self.assertEqual([x.tobytes() for x in buffers], before)
            obs.push(*item)

    def test_no_foreknowledge(self):
        obs0, batch0 = self.sample('sync')
        obs1, batch1 = self.sample('split1')
        for k in range(6):
            same(batch0[k][0], batch1[k][0])
            self.assertEqual(obs0.push(*batch0[k]), obs1.push(*batch1[k]))
        self.assertEqual(obs0.expected_seconds, .75)
        with self.assertRaises(ValueError):
            replay(HERE/'design.npz', 0)

    def test_edge_buffers(self):
        observer, batch = self.sample('sync')
        n = observer.state_bytes
        self.assertEqual(n, 1224)
        for sample in batch:
            observer.push(*sample)
            self.assertEqual(observer.state_bytes, n)


if __name__ == '__main__':
    unittest.main()
