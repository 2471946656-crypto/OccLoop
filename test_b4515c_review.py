"""Regression checks added after the independent replay. No study groups run."""
import unittest
import numpy as np
from b4513_reference import rescreen
from b4514_packets import paths
from b4515c_verify import reconstruct_policy
from b4515c_policy import policy
from b4515_grid import models
from test_b4515c import fixture


class LocalAudit(unittest.TestCase):
    def test_weight_units(self):
        for law in 'TQRJL':
            _, obs = fixture(law)
            x = obs['center']
            p = paths(x)
            diameter = np.linalg.norm(x[:, :5, 1] - x[:, :5, 0], axis=-1).mean(1)
            np.testing.assert_allclose(2*p['scale'], diameter[p['row']]**2, rtol=1e-14)

    def test_alternative_ranking(self):
        for name in 'TQRJL':
            _, obs = fixture(name)
            model, ties = models()
            measured = policy(obs, model, ties)
            x = obs['center']
            codes, f, _ = rescreen(x)
            other = reconstruct_policy(x, codes, f, measured['reading'], model, ties)
            for field, value in other.items():
                np.testing.assert_array_equal(value, measured[field])


if __name__ == '__main__':
    unittest.main()
