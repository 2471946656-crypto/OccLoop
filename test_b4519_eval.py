"""B45.19a invariants on invented inputs, timing examples and historical fit images."""
import unittest
import numpy as np
from b4518_core import ROOT, digest, same, load
from b4518d_eyes import MENU
from b4519_check import source_ids, trajectory, CASE
from b4519_design import CLOCKS, HERE, MODEL, SHAPE
from b4519_live import RiskObserver, replay, SPEC, WEIGHTS
from b4519_motion import assign, geometry
from b4519_policy import decide
from b4519_score import partition, pick, prefix_min


class RiskEvaluation(unittest.TestCase):
    def test_frozen_head_and_model(self):
        self.assertEqual(MODEL, WEIGHTS)
        self.assertEqual(digest(HERE/'selector.json'), MODEL)
        self.assertEqual(SPEC['rows'], 245760)
        self.assertEqual(len(SPEC['ordered_features_and_targets']), 48)
        self.assertEqual(SPEC['columns'], ['ordinary', 'high_wrong'])
        self.assertEqual(CLOCKS[-6:], ['Q', 'Z', 'L', 'Ord', 'Full', 'I'])

    def test_no_fault_or_world_in_prefix_min(self):
        # Two branches with opposing action costs and an identical sixth frame.
        key = np.zeros((2, 3), int)
        group = np.zeros(2, int)
        branch = np.array([0, 1])
        loss = np.array([[[0, 0, 0], [1, 1, 2]], [[1, 0, 1], [0, 0, 0]]])
        a = prefix_min(key, loss, group, branch, np.ones(2, int))
        same(a['prefix_floor'][0, 0], [1, 0, 1])
        self.assertFalse(a['known_branch_floor'].any())
        self.assertEqual(int(a['joint_rows'].sum()), 2)
        with self.assertRaises(AssertionError):
            prefix_min(key, loss, group, branch, branch)
        with self.assertRaises(AssertionError):
            partition(key, [branch])

    def test_sources_and_budget(self):
        shape = (40, 2, 2, 6, 6)
        raw = dict(link=np.arange(np.prod(shape)).reshape(shape), flip=np.arange(40) % 4+1)
        i, r, m, a, l, h, w = CASE
        self.assertEqual(tuple(SHAPE), (40, 2, 2, 2, 4, 4, 2))
        for slots in MENU:
            x = assign(raw, slots, CASE)
            pair, hit = source_ids(raw, CASE, slots)
            same(pair, x)
            self.assertEqual(len(slots), 9)
            for eye, row in enumerate((l, h)):
                y = pick(raw['link'], raw['flip'], i, r, m, 4*a+row, w, slots)
                same(pair[:, :, eye], y)
                g, rig, inv, bank, tick = np.unravel_index(y, shape)
                self.assertTrue((g == i[:, None]).all() and (rig == r[:, None]).all())
                same(inv.sum(1), m)
                self.assertTrue((hit[eye].sum(1) <= 1).all())
                same(bank, np.where(hit[eye][:, 5:] == 1, (2*a+1-w)[:, None], w[:, None]))
                self.assertTrue((tick == slots[None, 5:]-5).all())
        self.assertEqual(len(np.unique(MENU[:, 6])), 2)
        same(np.delete(MENU[0], 6), np.delete(MENU[1], 6))

    def test_analytic_optical_centers(self):
        split = load(ROOT/'design.npz')
        seed = int(split['fit_seed'][0])
        for law in ('F', 'D', 'C'):
            data, points = geometry(seed, 'F', split['hom'], law)
            target = trajectory({k:np.asarray(v)[None] for k, v in
                                 dict(seed=seed, **data).items()}, 0, law)
            np.testing.assert_allclose(points[..., 0]+1j*points[..., 1], target[:, 5:], atol=1.e-12)
            if law == 'F':
                start = points[int(data['parameters'][3] < 0), 0]
            else:
                self.assertEqual(np.array_equal(start, points[0, 0]), law == 'C')

    def test_six_templates_on_generic_observations(self):
        from b4519_template import template, cross_check
        g = np.random.default_rng(450019)
        s = g.choice([-1, 1], 120)
        a, b = g.normal(size=(2, len(s), 2, 2))
        eyes = g.normal(size=(len(s), 3, 2, 2, 2))
        mask = g.choice([1, 2, 3], len(s))
        for late in (False, True):
            args = s, a, b, eyes, late, mask
            cost, answer = template(*args)
            alt, prediction = cross_check(*args)
            np.testing.assert_allclose(cost, alt, atol=1.e-10, rtol=0.)
            same(answer, prediction)
            same(answer[mask < 3], mask[mask < 3] == 2)

    def test_receiver_has_no_future(self):
        packet = load(ROOT/'example_014.npz')
        prefix = {k:v if k == 'hom' else v[:6] for k, v in packet.items()}
        result = replay(prefix, 0)
        self.assertEqual(result, replay(prefix, 1))
        device = RiskObserver(packet['hom'])
        for t in zip(*(prefix[k] for k in ('gray', 'width', 'polarity', 'times')), strict=True):
            decision = device.push(*t)
        self.assertEqual(decision, result)
        act = decide(np.array([device._memory[2]]), device._center[:, 4],
                     device._eye[None, :, 0], SPEC)[0]
        self.assertEqual(decision['clock'], ('014', '034')[int(act[0, -1])])
        wrong_time = 1.25 if decision['clock'] == '014' else .75
        expected = device.expected_seconds
        with self.assertRaises(ValueError):
            device.push(packet['gray'][6], .021, 1, wrong_time)
        self.assertEqual(device.expected_seconds, expected)
        with self.assertRaises(ValueError):
            replay(dict(prefix, label=0), 0)


if __name__ == '__main__':
    unittest.main()
