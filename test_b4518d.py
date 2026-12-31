"""Fast protocol and model checks. No held-out images are needed."""
import unittest
import numpy as np
from b4518_core import TIMES, feed, digest
from b4518_probe import template
from b4518d_eyes import HERE, SHAPE, MENU, recipes, tracks, contrast
from b4518d_model import templates, joint, restrict
from b4518d_fit import PLAN
from b4518d_stats import family, samples


class SplitView(unittest.TestCase):
    def setUp(self):
        self.cases = np.indices(SHAPE).reshape(7, -1)
        self.fake = dict(link=np.arange(40*2*2*6*6).reshape(40, 2, 2, 6, 6),
                         flip=np.arange(40) % 4+1)
        rng = np.random.default_rng(459324)
        self.x = rng.standard_normal((200, 9, 2, 2))
        self.state = rng.standard_normal((200, 3))
        self.single = rng.standard_normal((200, 3, 2, 2, 2))

    def test_protocol(self):
        self.assertEqual(digest(HERE/'plan.md'), PLAN)
        self.assertEqual(len(set(family())), 58)
        self.assertEqual(len(list(family())), 58)
        self.assertEqual(sum(t[0] == 'R' for t in family()), 29)
        np.testing.assert_array_equal(samples(np.full(360, -3), 0), np.full(20000, -1080))

    def test_two_unilateral_substitutions(self):
        i, r, m, a, l, b, w = self.cases
        original = self.fake['link'], self.fake['flip'], i, r, m
        slate = [recipes(self.fake, s, self.cases) for s in MENU]
        for slots, take in zip(MENU, slate, strict=True):
            for camera, fault in enumerate([l, b]):
                solo = feed(*original, 4*a+fault, w, slots)
                np.testing.assert_array_equal(take[:, :, camera], solo)
                for j in range(4):
                    self.assertEqual(np.sum((l == b) & (fault == j))*3, np.sum((l != b) & (fault == j)))
            np.testing.assert_array_equal(take[l == b, :, 0], take[l == b, :, 1])
            np.testing.assert_array_equal(take[:, -1, 0], take[:, -1, 1])
        np.testing.assert_array_equal(slate[0][:, [0, 2, 3]], slate[1][:, [0, 2, 3]])

    def test_direction_feature_is_unordered(self):
        baseline = contrast(self.single)
        altered = self.single.copy()
        altered[:, 1, 1] = altered[:, 1, 1, ::-1].copy()
        np.testing.assert_allclose(baseline, contrast(altered[:, :, ::-1]), atol=1.e-13)
        np.testing.assert_allclose(contrast(self.single[:, :, [0, 0]]), 0.)
        self.assertTrue(((baseline >= 0) & (baseline <= 1.)).all())

    def test_common_endpoints(self):
        views = tracks(self.x, self.single)
        for j in (0, 1):
            np.testing.assert_array_equal(views[:, j, :5], self.x[:, :5])
            np.testing.assert_array_equal(views[:, j, 8], self.x[:, 8])
            np.testing.assert_array_equal(views[:, j, 5:8], self.single[:, :, j])

    def test_two_camera_template_reduces_to_one(self):
        identical = np.stack([self.x, self.x], 1)
        for s in MENU:
            guess, energy = templates(self.state, self.x, identical, TIMES[s])
            base, cost = template(self.state, self.x, TIMES[s], np.full(len(self.x), 3))
            np.testing.assert_allclose(energy[:, 0], cost, atol=1.e-13)
            np.testing.assert_allclose(energy[:, 1], 2*cost, atol=1.e-13)
            np.testing.assert_array_equal(guess[:, :2], base)
            views = tracks(self.x, self.single)
            alt = templates(self.state, self.x, views, TIMES[s])
            rev = templates(self.state, self.x, views[:, ::-1], TIMES[s])
            np.testing.assert_array_equal(alt[0], rev[0])
            np.testing.assert_allclose(alt[1], rev[1], atol=1.e-13)

    def test_empty_and_conflicting_sets_fail_open(self):
        mask, failed = joint(np.array([[1, 2], [0, 3], [4, 4], [1, 3], [3, 2], [3, 3]]))
        np.testing.assert_array_equal(mask, [3, 3, 3, 1, 2, 3])
        np.testing.assert_array_equal(failed, [1, 1, 1, 0, 0, 0])
        prev = np.tile([0, 1], (6, 8, 1))
        now = restrict(prev, mask)
        np.testing.assert_array_equal(now[:3], prev[:3])
        self.assertFalse(now[3].any())
        self.assertTrue(now[4].all())


if __name__ == '__main__':
    unittest.main()
