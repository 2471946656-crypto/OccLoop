"""Constructed cases only. No evaluation images, learned parameters or labels required."""
from itertools import product
from unittest import TestCase, main
from unittest.mock import patch
import numpy as np

from b4518d_eyes import MENU
from b4519c_motion import assign, ARMS
from b4519c_policy import clocks, combine, moved, clean, NEAR
from b4519c_design import CASE, ROWS
from b4519c_live import replay, TrustObserver
import b4519c_score as trial

same = np.testing.assert_array_equal


def axes(theta):
    vector = np.stack([np.cos(theta), np.sin(theta)], -1)
    return np.stack([-vector, vector], -2)


class TrustPolicy(TestCase):
    def test_convolution(self):
        x = np.array([-.93, -.456, -.11, -.008, 0., .1, .3, .53])
        delta = .008+(.105-.008)*(np.arange(10000)+.5)/10000
        density = clean(x[:, None]+np.r_[delta, -delta]).mean(1)
        np.testing.assert_allclose(moved(x), density, rtol=2.e-8)

    def test_clock_six_only(self):
        theta = np.array([[.28, .29], [-.55, -.64], [.6, -.62], [.57, .58]])
        early, scores = clocks(np.ones(4), axes(np.zeros(4)), axes(theta))
        same(early[:2], [[1, 1], [0, 0]])
        self.assertEqual(early[2, 1], 0)
        self.assertEqual(early[3, 1], 1)
        alt, other = clocks(-np.ones(4), axes(np.zeros(4)), axes(-theta[:, ::-1]))
        same(early, alt)
        np.testing.assert_allclose(scores, other, rtol=1.e-11)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            clocks(np.zeros(2), axes(np.zeros(2)), axes(np.zeros((2, 3))))
        with self.assertRaises(ValueError):
            clocks(np.ones(1), axes(np.array([np.nan])), axes(np.zeros((1, 2))))
        with self.assertRaises(ValueError):
            TrustObserver(None, 'truth')
        with self.assertRaises(ValueError):
            replay(dict(bad=True), 0)

    def test_single_and_veto(self):
        x = np.zeros((5, 3, 2))
        x[:, 0] = NEAR+.06
        x[0, 0, 0] = NEAR
        x[1, 0, 0] *= -1
        m = np.array([3, 3, 3, 1, 3])
        y = np.array([[0, 1], [1, 0], [0, 1], [0, 0], [0, 1]], 'i1')
        phases = np.zeros((5, 2), bool)
        phases[-1, 0] = True
        z, layer = combine(x, True, m, y, phases)
        same(z, [[0, 1], [1, 0], [1, 1], [0, 0], [1, 0]])
        same(layer, [1, 1, 1, 1, 0])

    def test_two_times_and_reverse(self):
        x = np.ones((2, 3, 2))
        x[:, 1] = -1.
        x[1, 2, 1] = -1.
        z, layer = combine(x, True, np.array([3, 3]), np.array([[0, 1], [1, 0]], 'i1'),
                           np.ones((2, 2), bool))
        same(layer, [2, 3])
        same(z, [[0, 0], [1, 1]])


class TrustBank(TestCase):
    def test_both_sources_all_schedules(self):
        link = np.broadcast_to(np.arange(6)[None, None, None, :, None], (40, 2, 2, 6, 6))
        raw = dict(link=link, flip=CASE[0][:40]+1)
        i, _, _, arm, l, r, w = CASE
        for b, slots in product(range(2), MENU):
            idx = assign(b, raw, slots, CASE)
            for j, tick in enumerate(slots[5:]):
                for cam, event in enumerate((l, r)):
                    turned = np.array([t[cam] == 'O' for t in ARMS[b]])[arm]
                    changed = np.array([5, 6, 8, 9])[event] == tick
                    same(idx[:, j, cam], np.where(changed, 2+2*cam+(turned ^ w), w))
        with self.assertRaises(ValueError):
            assign(2, raw, MENU[0], CASE)

    def test_exact_bound_and_leak_check(self):
        i, _, _, arm, l, r, w = CASE
        n = len(w)
        zeros = np.zeros((n, 2), 'i1')
        record = dict(pixels=np.zeros((n, 2, 8), 'i4'), pred=zeros[..., None],
                      address=zeros.copy(), mask=zeros+3, status=zeros,
                      clock=np.ones((n, 6), 'i1'), y=w)
        counts = trial.collisions([record, record], 'F')
        same(counts[0, 0], [4, 512, 512, 256, 32, 512])
        same(trial.PAIR[trial.PAIR], ROWS)
        record['address'][5, 1] = 1
        with self.assertRaises(AssertionError):
            trial.collisions([record, record], 'F')

    def test_scores_roles_and_sums(self):
        n = len(ROWS)
        zeros = np.zeros((n, 2), 'i1')
        choice = np.zeros((n, 12), 'i1')
        choice[:, 1] = 1
        out = dict(extra=np.zeros((n, 2, 8), 'i1'), added=np.zeros((n, 2, 2), 'i1'),
                   mask=zeros+3, policies=np.zeros((n, 2, 8, 2), 'i1'), address=zeros,
                   margins=np.zeros((n, 2, 3)), values=np.zeros((n, 2, 6)), layer=zeros+1,
                   native=zeros+3, stages=np.zeros((n, 2, 2), bool), choice=choice,
                   timings=choice[:, :6], lookup=np.zeros((2, n, 4), int), key=np.zeros((1, 2), int))
        y = CASE[6]
        guard = (y, {'loss':np.tile((20*y)[:, None], (1, 8))}, {'failed':y < 0})
        with patch.object(trial, 'screen', return_value=guard):
            g, _, _ = trial.evaluate(dict(flip=np.ones(40)), out, 0, 'F', np.zeros((1, 2)))
        same(g['loss'][..., trial.FOCUS], g['layer_loss'].sum(-2))
        same(g['layer_n'].sum(-1), g['n'])
        same(g['loss'][..., 0], 10*g['n'])

    def test_all_contrasts_and_signs(self):
        loss = np.zeros((120, 6, 4, 2, 6, 18), 'i4')
        g = dict(keep=np.arange(120) < 108, loss=loss, bounds=np.zeros((120, 6, 6, 6), 'i4'),
                 layer_loss=np.zeros((120, 6, 4, 2, 6, 4, 4), 'i4'))
        loss[..., 2, 10] = 20
        g['bounds'][:, :, 5, 3] = 1
        tests = trial.comparisons(g)
        self.assertEqual(len(tests), 28)
        self.assertEqual(tests[5]['net20'], 108*6*4*2*20)
        self.assertEqual(tests[12]['verdict'], 'worse')
        self.assertEqual(tests[16]['verdict'], 'better')
        self.assertEqual(tests[17]['verdict'], 'unresolved')
        self.assertEqual(tests[8]['denominator'], 82944)
        self.assertEqual(tests[0]['p'], 1.)


if __name__ == '__main__':
    main()
