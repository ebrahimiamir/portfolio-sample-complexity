"""Small deterministic numerical checks for the study's building blocks."""
import unittest

import numpy as np

from portfolio_study import (
    Q_VALUES,
    fast_population_product,
    population,
    qp,
    radius,
    solve_rsaa,
)


class PortfolioStudyTests(unittest.TestCase):
    def test_structured_covariance_product(self):
        _, covariance = population(12, seed=340034)
        w = np.arange(1, 13, dtype=float)
        w /= w.sum()
        np.testing.assert_allclose(fast_population_product(w), covariance @ w)

    def test_radius_at_simplex_vertex(self):
        for q in Q_VALUES:
            w = np.eye(8)[0]
            self.assertAlmostEqual(radius(8, q), 0.5 * np.linalg.norm(w - 1 / 8, ord=q) ** 2)

    def test_simplex_qp(self):
        mean, covariance = population(10, seed=340034)
        result = qp(5 * covariance, -mean, 1e-9)
        self.assert_feasible(result, 1e-9)

    def test_regularized_fits(self):
        mean, covariance = population(10, seed=340034)
        for q in Q_VALUES:
            with self.subTest(q=q):
                fit = solve_rsaa(5 * covariance, mean, q, 0.05, 1e-7)
                self.assert_feasible(fit, 1e-7)

    def assert_feasible(self, result, tolerance):
        weights = result["weights"]
        self.assertTrue(np.isfinite(weights).all())
        self.assertGreaterEqual(weights.min(), -1e-12)
        self.assertAlmostEqual(weights.sum(), 1.0)
        self.assertLessEqual(result["certificate"], tolerance)


if __name__ == "__main__":
    unittest.main()
