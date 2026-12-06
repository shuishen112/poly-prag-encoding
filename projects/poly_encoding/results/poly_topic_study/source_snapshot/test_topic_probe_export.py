"""Compare exported low-rank geometry with independently materialized updates."""

import importlib.util
import unittest


HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TopicUpdateGeometryTests(unittest.TestCase):
    def setUp(self):
        import torch
        from projects.poly_encoding.topic_probe_export import factor_inner, update_gram

        self.torch = torch
        self.factor_inner = factor_inner
        self.update_gram = update_gram
        self.generator = torch.Generator().manual_seed(2817)
        self.factors = [self.randn(shape) for shape in ((5, 2), (2, 7), (5, 2), (2, 7))]

    def randn(self, shape):
        return self.torch.randn(shape, generator=self.generator, dtype=self.torch.float64)

    def assert_scalar_close(self, actual, expected):
        self.assertAlmostEqual(float(actual), float(expected), delta=1e-10 * max(1., abs(float(expected))))

    def test_factor_inner_matches_dense_frobenius_for_different_inner_ranks(self):
        # Different ranks prevent accidentally assuming a shared rank or square
        # ambient matrix in the trace/Frobenius identity.
        a, b = self.randn((5, 2)), self.randn((2, 7))
        c, d = self.randn((5, 3)), self.randn((3, 7))
        expected = ((a @ b) * (c @ d)).sum()
        self.assert_scalar_close(self.factor_inner(a, b, c, d), expected)
        self.assert_scalar_close(self.factor_inner(c, d, a, b), expected)
        self.assert_scalar_close(self.factor_inner(a, b, a, b), (a @ b).square().sum())

    def test_update_gram_matches_dense_cross_and_residual_matrices(self):
        ac, bc, da, db = self.factors
        cross = ac @ db + da @ bc
        residual = da @ db
        actual = self.update_gram(*self.factors)
        expected = (cross.square().sum(), (cross * residual).sum(), residual.square().sum())
        for value, reference in zip(actual, expected):
            self.assert_scalar_close(value, reference)

    def test_gram_is_psd_and_yields_actual_document_update_distances(self):
        torch = self.torch
        ac, bc, da, db = self.factors
        xx, xy, yy = self.update_gram(*self.factors)
        gram = torch.tensor([[xx, xy], [xy, yy]], dtype=torch.float64)
        self.assertGreaterEqual(xx, 0.)
        self.assertGreaterEqual(yy, 0.)
        self.assertGreaterEqual(torch.linalg.eigvalsh(gram).min().item(), -1e-11)
        for q, r in ((-.8, .3), (.6, -.6), (.1, .1), (-.2, -.7)):
            with self.subTest(q=q, r=r):
                delta_q, delta_q2 = q - r, q*q - r*r
                distance = delta_q**2 * xx + 2*delta_q*delta_q2 * xy + delta_q2**2 * yy
                dense_q = (ac + q*da) @ (bc + q*db)
                dense_r = (ac + r*da) @ (bc + r*db)
                self.assertGreaterEqual(distance, -1e-11)
                self.assert_scalar_close(distance, (dense_q - dense_r).square().sum())
                # The LoRA multiplier acts on updates, so squared geometry
                # carries its square, with no extra doubled-rank rescaling.
                scale = 16.
                self.assert_scalar_close(distance * scale**2, ((dense_q-dense_r)*scale).square().sum())

    def test_shared_nonorthogonal_rank_basis_change_preserves_geometry(self):
        torch = self.torch
        ac, bc, da, db = self.factors
        basis = torch.tensor([[1.3, .4], [-.2, .8]], dtype=torch.float64)
        inverse = torch.linalg.inv(basis)
        changed = (ac @ basis, inverse @ bc, da @ basis, inverse @ db)
        for actual, expected in zip(self.update_gram(*changed), self.update_gram(*self.factors)):
            self.assert_scalar_close(actual, expected)

    def test_route_residual_coordinate_rescaling_preserves_update_distance(self):
        ac, bc, da, db = self.factors
        coefficient = 1.7
        old = self.update_gram(ac, bc, da, db)
        changed = self.update_gram(ac, bc, coefficient*da, coefficient*db)
        for q, r in ((-.8, .3), (.6, -.6)):
            def distance(gram, first, second):
                a, b = first-second, first*first-second*second
                xx, xy, yy = gram
                return a*a*xx + 2*a*b*xy + b*b*yy
            self.assert_scalar_close(distance(changed, q/coefficient, r/coefficient), distance(old, q, r))

    def test_zero_residuals_and_cancelled_cross_term_are_handled(self):
        torch = self.torch
        ac, bc, da, db = self.factors
        self.assertEqual(self.update_gram(ac, bc, torch.zeros_like(da), torch.zeros_like(db)), (0., 0., 0.))
        # X=Ac*Bc+(-Ac)*Bc=0, while Y=(-Ac)*Bc can remain nonzero.
        xx, xy, yy = self.update_gram(ac, bc, -ac, bc)
        self.assertAlmostEqual(xx, 0., delta=1e-10)
        self.assertAlmostEqual(xy, 0., delta=1e-10)
        self.assert_scalar_close(yy, (ac @ bc).square().sum())


if __name__ == "__main__":
    unittest.main()
