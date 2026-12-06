"""Check the inference ablation that retains one common update per bank."""

import importlib.util
import unittest
from unittest.mock import patch


HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class CommonOnceMathTests(unittest.TestCase):
    def setUp(self):
        import torch
        from projects.poly_encoding.popqa_common_once import common_once_factors
        from projects.poly_encoding.retrieved_poly import merged_common_residual_factors

        self.torch = torch
        self.once = common_once_factors
        self.original = merged_common_residual_factors
        generator = torch.Generator().manual_seed(593)
        self.factors = [
            torch.randn(shape, generator=generator, dtype=torch.float64)
            for shape in ((5, 2), (2, 7), (5, 2), (2, 7))
        ]

    def test_dense_formula_and_gradients_preserve_all_noncommon_terms(self):
        torch = self.torch
        factors = [value.clone().requires_grad_() for value in self.factors]
        ac, bc, da, db = factors
        q = torch.tensor([-0.8, 0.2, 0.65], dtype=torch.float64, requires_grad=True)
        a, b = self.once(*factors, q)
        # Expand each document independently, retaining the pure common term
        # once. This also distinguishes the ablation from averaging routes.
        expected = ac @ bc + sum(
            value * (ac @ db + da @ bc) + value.square() * (da @ db)
            for value in q
        )
        torch.testing.assert_close(a @ b, expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(a.shape, (5, 4))
        self.assertEqual(b.shape, (4, 7))
        target = torch.arange(35, dtype=torch.float64).reshape(5, 7) / 35
        actual_grads = torch.autograd.grad((a @ b * target).sum(), [*factors, q])
        reference_grads = torch.autograd.grad((expected * target).sum(), [*factors, q])
        for actual, reference in zip(actual_grads, reference_grads):
            torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)

    def test_difference_is_only_repeated_common_update_with_original_scaling(self):
        torch = self.torch
        ac, bc, _, _ = self.factors
        for routes in ([-0.8], [-0.8, 0.2, 0.65], [0.35] * 5):
            with self.subTest(routes=routes):
                original_a, original_b = self.original(*self.factors, routes)
                once_a, once_b = self.once(*self.factors, routes)
                scale = 32 / 2
                expected_difference = (len(routes) - 1) * (ac @ bc) * scale
                torch.testing.assert_close(
                    (original_a @ original_b - once_a @ once_b) * scale,
                    expected_difference,
                    rtol=1e-12,
                    atol=1e-12,
                )

    def test_single_document_factors_are_identical(self):
        torch = self.torch
        expected = self.original(*self.factors, [0.4])
        actual = self.once(*self.factors, [0.4])
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)

    def test_zero_routes_add_common_once_and_do_not_mutate_inputs(self):
        torch = self.torch
        before = [value.clone() for value in self.factors]
        q = torch.zeros(3, dtype=torch.float64)
        a, b = self.once(*self.factors, q)
        torch.testing.assert_close(a @ b, self.factors[0] @ self.factors[1])
        for value, reference in zip(self.factors, before):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        torch.testing.assert_close(q, torch.zeros_like(q), rtol=0, atol=0)

    def test_opposite_routes_keep_residual_squared_contribution(self):
        torch = self.torch
        one = torch.ones((1, 1), dtype=torch.float64)
        # Common=6, cross terms cancel, squared residual=2*(5*7)=70.
        a, b = self.once(2 * one, 3 * one, 5 * one, 7 * one, [-1, 1])
        self.assertEqual((a @ b).item(), 76)

    def test_input_validation_remains_in_force(self):
        for routes in ([], [[0.5]], [float("nan")], [float("inf")]):
            with self.subTest(routes=routes), self.assertRaises(ValueError):
                self.once(*self.factors, routes)
        invalid = self.factors.copy()
        invalid[2] = invalid[2][:, :1]
        with self.assertRaises(ValueError):
            self.once(*invalid, [0])


@unittest.skipUnless(HAS_TORCH, "requires torch")
class CommonOnceRetrievalTests(unittest.TestCase):
    """Use the production retrieval context without the transformer backend."""

    def setUp(self):
        import torch
        from types import SimpleNamespace
        from projects.poly_encoding import popqa_common_once, retrieved_poly

        self.torch = torch
        self.ablation = popqa_common_once
        self.retrieval = retrieved_poly
        torch.manual_seed(941)

        class Selector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(task_names=["doc_a", "doc_b", "doc_c"])
                self.logits = torch.nn.Parameter(torch.tensor(
                    [[1.5, -0.8], [-0.6, 0.9], [0.4, 0.1]], dtype=torch.float64
                ))

            def _get_weights(self, task_names):
                indices = [self.config.task_names.index(name) for name in task_names]
                weights = self.logits[indices].sigmoid()
                return (weights / weights.sum(-1, keepdim=True))[:, None, :]

        class Container(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_name = "model.layers.0.mlp.gate_proj"
                self.layer = torch.nn.Linear(3, 4, dtype=torch.float64)
                for name, shape in (("common_a", (3, 2)), ("common_b", (2, 4)),
                                    ("residual_a", (3, 2)), ("residual_b", (2, 4))):
                    setattr(self, name, torch.nn.Parameter(torch.randn(
                        shape, dtype=torch.float64
                    )))
                self.selector = Selector()
                self.scaling = 16.0
                self._enabled = True

            def forward(self, inputs):
                return self.container_forward(inputs)

            def container_forward(self, inputs):
                return self.layer(inputs)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.container = Container()

            def forward(self, inputs):
                return self.container(inputs)

        self.model = Model().eval()
        patcher = patch.object(
            retrieved_poly, "_common_residual_containers",
            side_effect=lambda model: {model.container.layer_name: model.container},
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        first = retrieved_poly.capture_common_residual_bank(self.model)
        with torch.no_grad():
            self.model.container.common_b.add_(0.25)
            self.model.container.residual_a.mul_(0.3)
            self.model.container.selector.logits.mul_(-1)
        self.model.container.scaling = 7.0
        second = retrieved_poly.capture_common_residual_bank(self.model)
        self.banks = {"first": first, "second": second}

    def test_one_common_per_bank_with_unchanged_scaling_state_and_routes(self):
        torch = self.torch
        references = [("first", "doc_a"), ("second", "doc_a"),
                      ("first", "doc_b"), ("second", "doc_b"), ("second", "doc_c")]
        x = torch.randn(2, 5, 3, dtype=torch.float64)
        before = {name: value.clone() for name, value in self.model.state_dict().items()}
        name = self.model.container.layer_name
        bank_before = {
            key: ({field: getattr(bank.layers[name], field).clone() for field in
                   ("common_a", "common_b", "residual_a", "residual_b")},
                  dict(bank.layers[name].q_by_document))
            for key, bank in self.banks.items()
        }
        expected = self.model.container.layer(x)
        removed = torch.zeros_like(expected)
        for bank_id, bank in self.banks.items():
            layer = bank.layers[name]
            docs = [doc for key, doc in references if key == bank_id]
            # Start from the independent document update sum, then remove only
            # duplicate common updates for this bank; the backbone stays once.
            for document in docs:
                q = layer.q_by_document[document]
                expected = expected + (
                    x @ (layer.common_a + q * layer.residual_a)
                    @ (layer.common_b + q * layer.residual_b)
                ) * layer.scaling
            excess = (len(docs) - 1) * (x @ layer.common_a @ layer.common_b) * layer.scaling
            expected = expected - excess
            removed = removed + excess
        with self.retrieval.retrieved_common_residual(self.model, self.banks, references):
            original = self.model(x)
        with self.ablation.common_once_merge():
            with self.retrieval.retrieved_common_residual(self.model, self.banks, references):
                actual = self.model(x)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(original - actual, removed, rtol=1e-12, atol=1e-12)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        for key, bank in self.banks.items():
            factors, routes = bank_before[key]
            for field, value in factors.items():
                torch.testing.assert_close(getattr(bank.layers[name], field), value, rtol=0, atol=0)
            self.assertEqual(dict(bank.layers[name].q_by_document), routes)
        self.assertFalse(self.model.training)
        self.assertTrue(self.model.container._enabled)
        self.assertNotIn("container_forward", self.model.container.__dict__)
        self.assertNotIn("_retrieved_common_residual_active", self.model.__dict__)

    def test_exception_restores_merge_function_and_instance_method(self):
        original_helper = self.retrieval.merged_common_residual_factors
        original_forward = self.model.container.container_forward
        self.model.container.container_forward = original_forward
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            with self.ablation.common_once_merge():
                self.assertIsNot(self.retrieval.merged_common_residual_factors, original_helper)
                with self.retrieval.retrieved_common_residual(
                    self.model, self.banks, [("first", "doc_a"), ("first", "doc_b")]
                ):
                    raise RuntimeError("generation failed")
        self.assertIs(self.retrieval.merged_common_residual_factors, original_helper)
        self.assertIs(self.model.container.__dict__["container_forward"], original_forward)
        self.assertNotIn("_retrieved_common_residual_active", self.model.__dict__)
        with self.ablation.common_once_merge():
            self.assertIsNot(self.retrieval.merged_common_residual_factors, original_helper)
        self.assertIs(self.retrieval.merged_common_residual_factors, original_helper)


if __name__ == "__main__":
    unittest.main()
