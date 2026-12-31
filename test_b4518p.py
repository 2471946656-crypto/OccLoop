"""B45.18a: no test-set tuning. Use analytic cases and old development only."""
import unittest
import numpy as np
from b4515i_bank import phases
from b4518_core import scene, same
from b4518p_design import displacement, paused_entry
from b4518p_check import motion
from b4518p_tree import COST, analyze, causal_pairs, causal_worlds, canonical, paired


class Motion(unittest.TestCase):
    def test_taps(self):
        t = np.linspace(-.012, .012, 21)
        same(displacement(t, 1.1), t*0)
        with self.assertRaises(ValueError):
            displacement(np.array([.21]), .8)

    def test_matches_early_history_and_late_endpoints(self):
        t = np.linspace(-.20, 0., 3001)
        for u in [.8, .95, 1.1]:
            early = phases(t, 'F', u, 1.)[0]
            np.testing.assert_allclose(early, displacement(t, u), rtol=0., atol=1.e-14)
            np.testing.assert_allclose(-early, displacement(-t, u), rtol=0., atol=1.e-14)
            for a in [-.20, .20]:
                d = 1.e-7*np.sign(a)
                y = displacement(np.array([a, a-d]), u)
                self.assertAlmostEqual(y[0], u*a, places=12)
                self.assertAlmostEqual((y[0]-y[1])/d, u, places=5)

    def test_speed_envelope(self):
        t = np.linspace(-.20, .20, 40001)
        for u in [.8, 1.1]:
            theta = displacement(t, u)
            rate = np.diff(theta)/(t[1]-t[0])
            self.assertGreaterEqual(rate.min(), 0.)
            self.assertLess(rate.max(), 1.28)
            self.assertLess(abs(np.diff(rate)/(t[1]-t[0])).max(), 110.01)

    def test_original_camera(self):
        for suffix in ['', 'T']:
            f, d = (scene('dev', k+suffix, 0) for k in 'FD')
            d['stop'] = paused_entry(d, bool(suffix))
            motion(f, d, suffix)
            for a in range(2):
                groups = list(paired(f, d, a))
                self.assertEqual(len(groups), 2*40*2*2)
                self.assertTrue(all(x[3][1] == COST for x in groups))


class Decisions(unittest.TestCase):
    def test_extremes(self):
        null = [(0,)*16]*11
        self.assertEqual(causal_pairs(null), 8)
        self.assertEqual(causal_worlds(null), 8)
        for position in (0, 1, 10):
            distinct = null.copy()
            distinct[position] = tuple(range(16))
            self.assertEqual(causal_pairs(distinct), 0)
            self.assertEqual(causal_worlds(distinct), 0)

    def test_signed_cases(self):
        random = np.random.default_rng(451819)
        for _ in range(200):
            data = [canonical(x) for x in random.integers(3, size=(11, 16))]
            data[0] = data[-1] = (0,)*16
            self.assertEqual(causal_pairs(data), causal_worlds(data))

    def test_decision_tree_needs_prefix(self):
        tail = []
        for j in range(3):
            for tick in range(j, j+3):
                values = []
                for k in range(16):
                    late = k >= 8
                    windows = (3, 4) if late else (0, 1)
                    event = (0, 1, 3, 4)[(k//2)%4]
                    values.append(1+k%2 if tick in windows and event != tick else 0)
                tail.append(tuple(values))
        tail.append((0,)*16)
        shared = analyze(tuple([(0,)*16]+tail))
        info = analyze(tuple([(0,)*8+(1,)*8]+tail))
        self.assertEqual(shared, (1, COST, True, True, True))
        self.assertEqual(info[0], 0)
        self.assertEqual(min(info[1]), 1)


if __name__ == '__main__':
    unittest.main()
