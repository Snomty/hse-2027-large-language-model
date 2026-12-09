import unittest

import numpy as np

from solution import SpeculativeSampler, query, update_memory


class TestSpeculativeSampler(unittest.TestCase):
    def test_identical_distributions_accept_every_sample(self):
        q = np.array([0.25, 0.0, 0.5, 0.25])
        p = q.copy()
        sampler = SpeculativeSampler(q, p)
        proposals = [0, 2, 3, 2, 0, 3]

        results = [sampler.accept_or_resample(sample) for sample in proposals]

        self.assertEqual(results, proposals)

    def test_overlapping_distributions_match_target_with_maximal_acceptance(self):
        q = np.array([0.40, 0.20, 0.25, 0.15, 0.0])
        p = np.array([0.10, 0.15, 0.55, 0.0, 0.20])
        sampler = SpeculativeSampler(q, p)
        rng = np.random.default_rng(42)
        proposals = rng.choice(q.size, size=100_000, p=q)

        results = np.array([
            sampler.accept_or_resample(sample) for sample in proposals.tolist()
        ])

        frequencies = np.bincount(results, minlength=p.size) / proposals.size
        np.testing.assert_allclose(frequencies, p, atol=0.015, rtol=0)
        acceptance_rate = (results == proposals).mean()
        self.assertAlmostEqual(acceptance_rate, np.minimum(q, p).sum(), delta=0.015)


class TestLinearAttention(unittest.TestCase):
    def test_recalls_all_orthonormal_keys(self):
        keys = np.array([
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0, 1.0],
        ]) / 2.0
        values = np.array([
            [1.0, -2.0, 3.0, 0.5],
            [4.0, 0.5, -1.0, 2.0],
            [-3.0, 2.0, 0.5, -4.0],
            [2.0, -1.0, 5.0, 3.0],
        ])
        S = np.random.default_rng(42).standard_normal((4, 4))

        for k, v in zip(keys, values):
            S = update_memory(S, k, v)

        for k, v in zip(keys, values):
            np.testing.assert_allclose(query(S, k), v, atol=1e-12)

    def test_recalls_latest_value_immediately(self):
        S = np.array([[1.0, 2.0], [4.0, 5.0]])
        k = np.array([3.0, -4.0]) / 5.0
        v = np.array([2.0, 0.0])

        S = update_memory(S, k, v)

        np.testing.assert_allclose(query(S, k), v, atol=1e-12)

    def test_writes_to_orthogonal_keys_preserve_value(self):
        S = np.random.default_rng(42).standard_normal((3, 3))
        k = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
        v = np.array([-2.0, 3.0, 1.0])
        other_keys = np.array([
            [1.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, -1.0, 2.0],
            [1.0, -1.0, 0.0],
        ])
        other_keys = other_keys / np.linalg.norm(other_keys, axis=1, keepdims=True)
        other_values = np.array([
            [1.0, 4.0, -2.0],
            [-3.0, 2.0, 5.0],
            [0.5, -1.0, 4.0],
            [2.0, 5.0, -3.0],
        ])

        S = update_memory(S, k, v)
        for other_key, other_value in zip(other_keys, other_values):
            S = update_memory(S, other_key, other_value)
            np.testing.assert_allclose(query(S, k), v, atol=1e-12)

    def test_rewriting_same_pair_preserves_memory(self):
        S = np.array([[1.0, 2.0], [4.0, 5.0]])
        k = np.array([3.0, 4.0]) / 5.0
        v = np.array([2.0, -1.0])

        S = update_memory(S, k, v)
        expected = S.copy()
        S = update_memory(S, k, v)

        np.testing.assert_allclose(S, expected, atol=1e-12)

    def test_query_combines_stored_values(self):
        S = np.random.default_rng(42).standard_normal((2, 2))
        keys = np.array([[3.0, 4.0], [-4.0, 3.0]]) / 5.0
        values = np.array([[2.0, -1.0], [3.0, 5.0]])
        weight = 1.0 / np.sqrt(2.0)

        for k, v in zip(keys, values):
            S = update_memory(S, k, v)

        q = weight * keys.sum(axis=0)
        expected = weight * values.sum(axis=0)
        np.testing.assert_allclose(query(S, q), expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
