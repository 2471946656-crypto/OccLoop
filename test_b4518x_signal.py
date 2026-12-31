"""Replay diagnostic scores with the sealed public image packets."""
import json
import unittest
import numpy as np
from b4518_core import digest, load
from b4518x_design import HERE, paths
from b4518x_signal import Geometric, indicators, replay
from b4518x_witness import sample


class ReplayIndicators(unittest.TestCase):
    def test_midrank_and_all_causal_actions(self):
        from b4518x_order import ranks
        from b4518x_partition import exhaustive
        self.assertEqual(exhaustive(), 18)
        score = np.array([0., 0., 1., 1., 2.])
        truth = np.array([True, False, False, True, True])
        self.assertEqual(ranks(truth, score), (8, 12))
        self.assertEqual(ranks(truth, -score), (4, 12))
        self.assertEqual(ranks(truth, score*0.), (6, 12))

    def test_public_witnesses(self):
        witnesses = json.loads((HERE/'witness.json').read_bytes())
        self.assertEqual(witnesses['lock'], digest(HERE/'bound.json'))
        out = load(paths('F', 0)[1])
        for meta in witnesses['examples'].values():
            source = HERE/meta['file']
            self.assertEqual(meta['hash'], digest(source))
            packet = load(source)
            row = meta['rows'][0]
            slot = int(out['choice'][row, 6])
            x = replay(packet, 0)
            self.assertEqual(x['answer'], meta['result'])
            self.assertEqual(x, replay(packet, 1))
            self.assertEqual(x['clock'], meta['request']['clock'])
            for i in meta['rows']:
                self.assertAlmostEqual(x['hints']['J_margin'], out['margins'][i, slot, 2], delta=1e-8)
            with self.assertRaises(ValueError):
                replay(dict(packet, truth=np.array(1)), 0)
            with self.assertRaises(ValueError):
                indicators(Geometric(packet['hom']))

    def test_both_panels_all_motion_and_camera_conditions(self):
        # One fixed item in each shard and motion. Use the opposite execution
        # from the witness checks and one coincident and one split pair of faults.
        for j in range(10):
            for law in ('F', 'D', 'FT', 'DT'):
                raw, out = (load(p) for p in paths(law, j))
                i = j
                rng = np.random.default_rng([451821, raw['seed'][i]])
                rig, mode = rng.integers(2, size=2)
                for l, r in [(j % 4, j % 4), (j % 4, (j+1) % 4)]:
                    p, row, k, _ = sample(raw, out, i, rig, 1-mode, l, r, j % 2)
                    rec = replay(p, j % 2)
                    h = rec['hints']
                    target = out['margins'][row, k, 2]
                    self.assertAlmostEqual(h['J_margin'], target, delta=1e-8)
                    self.assertEqual(h['low_J'], bool(abs(target) < np.log(19.)))
                    z = out['each'][out['lookup'][k, row, :3]]
                    v = z[:, :, 1]-z[:, :, 0]
                    acute = (2*((v[:, 0]*v[:, 1]).sum(1))**2 < np.prod((v*v).sum(2), axis=1))
                    self.assertEqual(h['repeated_disagreement'], bool(acute.sum() >= 2))
                    self.assertEqual(rec['answer']['forced']['J'], out['policies'][row, k, 4, j % 2])


if __name__ == '__main__':
    unittest.main()
