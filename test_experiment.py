import unittest
import numpy as np
from experiment import D, K, EPS, gradient, moments, score, train


class Tests(unittest.TestCase):
    def test_derivatives(self):
        rng = np.random.default_rng(42)
        params = .1*rng.normal(size=(K, 1+2*D))
        x, y = rng.normal(size=(2, 20, D))
        for eps in (.1, EPS):
            expected = gradient(x, y, params, eps)
            numeric = np.empty_like(params)
            for i in np.ndindex(params.shape):
                d = np.zeros_like(params)
                d[i] = 1e-5
                numeric[i] = (gradient(x, y, params+d, eps, True)
                              - gradient(x, y, params-d, eps, True))/2e-5
            np.testing.assert_allclose(expected, numeric, atol=2e-6, rtol=2e-6)

    def test_conditional(self):
        x = np.eye(D)
        m, c = moments(x, np.zeros((K, 1+2*D)))
        np.testing.assert_allclose(m, x)
        np.testing.assert_allclose(c, np.tile(EPS*np.eye(D), (D, 1, 1)))
        np.testing.assert_allclose(score((m+1, 4*c), (m, c), D), [100, 1])

    def test_pairing(self):
        args = (0, "direct", 10, "pilot")
        self.assertEqual(train(args), train(args))

    def test_mixture_covariance(self):
        params = np.zeros((2, 1+2*D))
        params[:, 1] = [-1., 1.]
        m, c = moments(np.zeros((1, D)), params)
        np.testing.assert_allclose(m, 0)
        expected = EPS*np.eye(D)
        expected[0, 0] += 1
        np.testing.assert_allclose(c[0], expected)

    def test_latent_metrics_on_identity(self):
        from ffhq import evaluate
        x = np.random.default_rng(42).normal(size=(20, 3))
        # Near-zero sampling noise and an identity conditional mean.
        result = evaluate(x, x, np.zeros((1, 7)), 1e-20)
        np.testing.assert_allclose(result, [0, 0, 1], atol=1e-8)
