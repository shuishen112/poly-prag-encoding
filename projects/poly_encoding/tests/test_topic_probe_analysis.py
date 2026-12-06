"""Check geometry, sign invariance, masked ranks and causal donor assignments."""

import importlib.util
import itertools
import unittest


HAS_NUMERICS = all(importlib.util.find_spec(name) is not None for name in ("numpy", "scipy"))


@unittest.skipUnless(HAS_NUMERICS, "requires numpy and scipy")
class TopicProbeMathTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from projects.poly_encoding import topic_probe_analysis as module

        self.np = np
        self.module = module

    def test_gram_geometry_matches_explicit_dense_updates(self):
        np = self.np
        rng = np.random.default_rng(819)
        q = rng.uniform(-0.8, 0.8, size=(5, 3))
        gram = {key: [] for key in ("xx", "xy", "yy")}
        layers = []
        for _ in range(3):
            ac, da = rng.normal(size=(2, 4, 2))
            bc, db = rng.normal(size=(2, 2, 6))
            x, y = ac @ db + da @ bc, da @ db
            gram["xx"].append(float((x*x).sum()))
            gram["xy"].append(float((x*y).sum()))
            gram["yy"].append(float((y*y).sum()))
            layers.append((ac, bc, da, db))
        actual = self.module.bank_distances(q, gram)
        expected = np.zeros((5, 5))
        for i in range(5):
            for j in range(5):
                for layer, (ac, bc, da, db) in enumerate(layers):
                    left = (ac + q[i, layer]*da) @ (bc + q[i, layer]*db)
                    right = (ac + q[j, layer]*da) @ (bc + q[j, layer]*db)
                    expected[i, j] += ((left-right)**2).sum() * 16**2 / 3
        np.testing.assert_allclose(actual["update"], expected, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(actual["route"], ((q[:, None]-q[None, :])**2).mean(-1))

    def test_expert_label_sign_swap_preserves_both_geometries(self):
        np = self.np
        q = np.array([[0.4, -0.5], [-0.2, 0.8], [0.1, 0.3]])
        gram = {"xx": [3, 4], "xy": [0.8, -0.7], "yy": [2, 5]}
        original = self.module.bank_distances(q, gram)
        sign = np.array([-1, 1])
        swapped = self.module.bank_distances(q*sign, {**gram, "xy": np.array(gram["xy"])*sign})
        for geometry in original:
            np.testing.assert_allclose(original[geometry], swapped[geometry], rtol=0, atol=0)

    def test_invalid_gram_is_rejected(self):
        with self.assertRaises(ValueError):
            self.module.bank_distances([[0.1], [0.5]], {"xx": [1], "xy": [2], "yy": [1]})

    def test_tie_average_spearman_and_collapsed_banks(self):
        np = self.np
        from scipy.stats import spearmanr

        first, second = [1, 1, 3, 4, 5], [2, 3, 3, 1, 5]
        rho, status = self.module.spearman_or_zero(first, second)
        self.assertAlmostEqual(rho, float(spearmanr(first, second).statistic))
        self.assertEqual(status, "ok")
        self.assertEqual(self.module.spearman_or_zero([1, 2, 3], [0, 0, 0]), (0.0, "constant_geometry"))
        self.assertEqual(self.module.spearman_or_zero([1, 1, 1], [0, 0, 0]), (0.0, "constant_both"))
        self.assertEqual(self.module.spearman_or_zero([1, 2], [2, 1]), (0.0, "insufficient_pairs"))
        normalized, collapsed = self.module.normalized_ranks(np.array([[0, 0, 0], [1, 2, 3]]))
        np.testing.assert_array_equal(collapsed, [True, False])
        self.assertEqual(float(normalized[0].sum()), 0)

    def test_fixed_pair_mask_requires_reranking_after_row_permutation(self):
        np = self.np
        q = np.array([[0.0], [0.1], [0.4], [0.9]])
        d = (q-q.T)**2
        i, j = np.triu_indices(4, 1)
        mask = np.array([False, True, True, True, True, False])
        permutations = np.array([[0, 1, 2, 3], [2, 0, 3, 1]])
        null_y = -d[permutations[:, i], permutations[:, j]][:, mask]
        ranks, _ = self.module.normalized_ranks(null_y)
        for index, permutation in enumerate(permutations):
            explicit = -d[np.ix_(permutation, permutation)][i, j][mask]
            expected, _ = self.module.normalized_ranks(explicit)
            np.testing.assert_allclose(ranks[index], expected, rtol=0, atol=0)

    def test_near_far_assignments_are_optimal_full_derangements(self):
        np = self.np
        distance = np.array([[0, 0.1, 0.8, 0.9], [0.1, 0, 0.7, 0.6],
                             [0.8, 0.7, 0, 0.2], [0.9, 0.6, 0.2, 0]])
        valid = [p for p in itertools.permutations(range(4)) if all(i != p[i] for i in range(4))]
        costs = [sum(distance[i, p[i]] for i in range(4)) for p in valid]
        for far, expected in ((False, min(costs)), (True, max(costs))):
            actual = self.module.derangement_assignment(distance, far=far)
            self.assertEqual(len(set(actual)), 4)
            self.assertTrue(all(i != actual[i] for i in range(4)))
            self.assertAlmostEqual(sum(distance[i, actual[i]] for i in range(4)), expected)

    def test_rng_streams_are_independent_of_bank_iteration_order(self):
        np = self.np
        first = self.module._rng(42, "permutation", "hash10", "bank_000").permutation(10)
        self.module._rng(42, "permutation", "hash10", "bank_001").permutation(10)
        repeated = self.module._rng(42, "permutation", "hash10", "bank_000").permutation(10)
        np.testing.assert_array_equal(first, repeated)


if __name__ == "__main__":
    unittest.main()
