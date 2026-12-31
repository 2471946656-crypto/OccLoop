"""Tests for the post-score integer checks. No new scoring or training."""
from unittest import TestCase
from math import comb
import numpy as np
from b4517_exact import polynomial,quantile,exhaustive,verdict
from b4517_stress import bounds,knapsack,zero_crossing


class Resampling(TestCase):
    def test_binomial(self):
        for n in (1,2,9,100):
            self.assertEqual(polynomial([1,1],n),[comb(n,j) for j in range(n+1)])

    def test_degenerate_and_boundary_mass(self):
        self.assertEqual(polynomial([5],4),[625])
        self.assertEqual(quantile((5,),4),(0,0))
        # Equality counts in the left inverse of the discrete distribution.
        self.assertEqual(quantile((1,38,1),1),(0,1))
        self.assertEqual(quantile((1,0,1),1),(0,2))
        self.assertEqual(exhaustive(),30)

    def test_invalid(self):
        for f in ([],[0,1],[1,-1,2],[1,0]):
            with self.assertRaises(ValueError):
                polynomial(f,3)

    def test_decisions(self):
        self.assertEqual(verdict(80,80,0,40,100),'better')
        self.assertEqual(verdict(-80,0,80,-100,-40),'worse')
        self.assertEqual(verdict(80,80,0,0,100),'unresolved')
        self.assertEqual(verdict(80,50,49,50,100),'unresolved')
        self.assertEqual(verdict(0,0,0,0,0),'unresolved')


class Reversal(TestCase):
    def test_exact_k(self):
        stable=[2,-1,0]
        changes=[[-1,0,2],[1,-2,1]]
        low,high=bounds(stable,changes)
        np.testing.assert_array_equal(low,[1,-2,-3,-2])
        np.testing.assert_array_equal(high,[1,3,4,3])
        np.testing.assert_array_equal((low,high),knapsack(stable,changes))

    def test_uniform_mixture(self):
        self.assertEqual(zero_crossing(6,-3),'2/3')
        self.assertEqual(zero_crossing(4,0),'1')
        self.assertEqual(zero_crossing(4,4),'')
        self.assertEqual(zero_crossing(-1,1),'0')

    def test_incomplete_groups(self):
        with self.assertRaises(ValueError):
            bounds([2,1],[[2]])
