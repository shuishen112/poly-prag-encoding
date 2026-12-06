"""Check exact document-update sums and reversible retrieval inference contexts."""

import importlib.util
import unittest
from unittest.mock import patch


HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_BACKEND = HAS_TORCH and importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class RetrievedPolyMathTests(unittest.TestCase):
    def setUp(self):
        import torch
        from projects.poly_encoding.retrieved_poly import (
            merged_common_residual_factors,
        )

        self.torch = torch
        self.merge = merged_common_residual_factors
        generator = torch.Generator().manual_seed(827)
        self.factors = [
            torch.randn(shape, generator=generator, dtype=torch.float64)
            for shape in ((5, 2), (2, 7), (5, 2), (2, 7))
        ]

    def test_sum_and_gradients_match_explicit_document_updates(self):
        torch = self.torch
        factors = [value.clone().requires_grad_() for value in self.factors]
        q = torch.tensor([-0.8, 0.2, 0.65], dtype=torch.float64, requires_grad=True)
        a, b = self.merge(*factors, q)
        ac, bc, da, db = factors
        expected = sum((ac + value * da) @ (bc + value * db) for value in q)
        torch.testing.assert_close(a @ b, expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(a.shape, (5, 4))
        self.assertEqual(b.shape, (4, 7))
        target = torch.arange(35, dtype=torch.float64).reshape(5, 7) / 35
        actual_grad = torch.autograd.grad((a @ b * target).sum(), [*factors, q])
        expected_grad = torch.autograd.grad((expected * target).sum(), [*factors, q])
        for actual, reference in zip(actual_grad, expected_grad):
            torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)

    def test_opposite_routes_retain_residual_squared_term(self):
        torch = self.torch
        zero = torch.zeros((1, 1), dtype=torch.float64)
        one = torch.ones_like(zero)
        a, b = self.merge(zero, zero, one, one, [-1, 1])
        self.assertEqual((a @ b).item(), 2)
        # The tempting "average q, then multiply factors" shortcut loses it.
        averaged_route_update = (zero + 0 * one) @ (zero + 0 * one)
        self.assertEqual(averaged_route_update.item(), 0)

    def test_repeated_routes_preserve_count_and_original_lora_scale(self):
        torch = self.torch
        ac, bc, da, db = self.factors
        a, b = self.merge(*self.factors, [0.35, 0.35, 0.35])
        original_scaling = 32 / 2
        expected = 3 * ((ac + 0.35 * da) @ (bc + 0.35 * db)) * original_scaling
        torch.testing.assert_close(a @ b * original_scaling, expected)
        wrong_doubled_rank_scaling = 32 / a.shape[1]
        self.assertFalse(torch.allclose(a @ b * wrong_doubled_rank_scaling, expected))

    def test_reject_invalid_shapes_and_routes(self):
        torch = self.torch
        for q in ([], [[0.5]], [float("nan")], [float("inf")]):
            with self.subTest(q=q), self.assertRaises(ValueError):
                self.merge(*self.factors, q)
        invalid = self.factors.copy()
        invalid[2] = invalid[2][:, :1]
        with self.assertRaises(ValueError):
            self.merge(*invalid, [0])
        invalid = self.factors.copy()
        invalid[1] = invalid[1].to(torch.float32)
        with self.assertRaises(ValueError):
            self.merge(*invalid, [0])


@unittest.skipUnless(HAS_TORCH, "requires torch")
class RetrievedPolyContextTests(unittest.TestCase):
    """Exercise the real context API on a tiny linear layer without MTTL deps."""

    def setUp(self):
        import torch
        from projects.poly_encoding import retrieved_poly

        self.torch = torch
        self.module = retrieved_poly
        torch.manual_seed(945)

        class Selector(torch.nn.Module):
            def __init__(self):
                from types import SimpleNamespace

                super().__init__()
                self.config = SimpleNamespace(task_names=["doc_a", "doc_b"])
                self.logits = torch.nn.Parameter(
                    torch.tensor([[1.5, -0.8], [-0.6, 0.9]], dtype=torch.float64)
                )

            def _get_weights(self, task_names):
                index = [self.config.task_names.index(name) for name in task_names]
                value = self.logits[index].sigmoid()
                return (value / value.sum(-1, keepdim=True))[:, None, :]

        class Container(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_name = "model.layers.0.mlp.gate_proj"
                self.layer = torch.nn.Linear(3, 4, dtype=torch.float64)
                self.common_a = torch.nn.Parameter(
                    torch.randn(3, 2, dtype=torch.float64)
                )
                self.common_b = torch.nn.Parameter(
                    torch.randn(2, 4, dtype=torch.float64)
                )
                self.residual_a = torch.nn.Parameter(
                    torch.randn(3, 2, dtype=torch.float64)
                )
                self.residual_b = torch.nn.Parameter(
                    torch.randn(2, 4, dtype=torch.float64)
                )
                self.selector = Selector()
                self.scaling = 7.0
                self._enabled = True

            def forward(self, input):
                return self.container_forward(input)

            def container_forward(self, input):
                weights = self.selector._get_weights(["doc_a"])
                q = weights[0, 0, 0] - weights[0, 0, 1]
                return self.layer(input) + (
                    input @ (self.common_a + q * self.residual_a)
                    @ (self.common_b + q * self.residual_b)
                ) * self.scaling

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.container = Container()

            def forward(self, input):
                return self.container(input)

        self.model = Model().eval()
        self.patcher = patch.object(
            retrieved_poly,
            "_common_residual_containers",
            side_effect=lambda model: {model.container.layer_name: model.container},
        )
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def make_banks(self):
        torch = self.torch
        first = self.module.capture_common_residual_bank(self.model)
        with torch.no_grad():
            self.model.container.common_b.add_(0.25)
            self.model.container.residual_a.mul_(0.3)
            self.model.container.selector.logits.mul_(-1)
        self.model.container.scaling = 3.0
        second = self.module.capture_common_residual_bank(self.model)
        return {"first": first, "second": second}

    def test_cross_bank_sum_and_snapshot_independence(self):
        torch = self.torch
        banks = self.make_banks()
        references = [("first", "doc_a"), ("second", "doc_b"), ("first", "doc_b")]
        x = torch.randn(2, 5, 3, dtype=torch.float64)
        expected = self.model.container.layer(x)
        name = self.model.container.layer_name
        for bank_id, doc_id in references:
            layer = banks[bank_id].layers[name]
            q = layer.q_by_document[doc_id]
            expected = expected + (
                x @ (layer.common_a + q * layer.residual_a)
                @ (layer.common_b + q * layer.residual_b)
            ) * layer.scaling
        before = {
            name: value.clone() for name, value in self.model.state_dict().items()
        }
        with self.module.retrieved_common_residual(self.model, banks, references):
            torch.testing.assert_close(self.model(x), expected, rtol=1e-12, atol=1e-12)
        self.assertFalse(self.model.training)
        self.assertNotIn("container_forward", self.model.container.__dict__)
        self.assertNotIn("_retrieved_common_residual_active", self.model.__dict__)
        for name, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
        first_layer = banks["first"].layers[self.model.container.layer_name]
        self.assertNotEqual(
            first_layer.common_a.data_ptr(), self.model.container.common_a.data_ptr()
        )
        self.assertNotEqual(
            first_layer.common_b.data_ptr(), self.model.container.common_b.data_ptr()
        )

    def test_exception_restores_methods_and_prior_instance_override(self):
        torch = self.torch
        banks = self.make_banks()
        original = self.model.container.container_forward
        # An existing instance override must survive too, not just class methods.
        self.model.container.container_forward = original
        x = torch.randn(1, 3, dtype=torch.float64)
        before = self.model(x).clone()
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            with self.module.retrieved_common_residual(
                self.model, banks, [("first", "doc_a")]
            ):
                raise RuntimeError("generation failed")
        self.assertIs(self.model.container.__dict__["container_forward"], original)
        torch.testing.assert_close(self.model(x), before, atol=0, rtol=0)
        self.assertNotIn("_retrieved_common_residual_active", self.model.__dict__)

    def test_validation_and_nesting_do_not_leave_a_partial_context(self):
        banks = self.make_banks()
        for references in ([], [("missing", "doc_a")], [("first", "missing")]):
            with self.subTest(references=references), self.assertRaises(ValueError):
                with self.module.retrieved_common_residual(
                    self.model, banks, references
                ):
                    self.fail("invalid retrieval entered context")
            self.assertNotIn("container_forward", self.model.container.__dict__)
            self.assertNotIn("_retrieved_common_residual_active", self.model.__dict__)
        references = [("first", "doc_a")]
        with self.module.retrieved_common_residual(self.model, banks, references):
            current = self.model.container.container_forward
            with self.assertRaises(ValueError):
                with self.module.retrieved_common_residual(
                    self.model, banks, references
                ):
                    self.fail("nested context entered")
            self.assertIs(self.model.container.container_forward, current)
        self.model.train()
        with self.assertRaises(ValueError):
            with self.module.retrieved_common_residual(self.model, banks, references):
                self.fail("training model entered inference context")


@unittest.skipUnless(HAS_BACKEND, "requires torch and transformers")
class RetrievedPolyBackendTests(unittest.TestCase):
    def test_real_poly_single_document_matches_native_forward(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from projects.poly_encoding.case_study import build_adapter_model
        from projects.poly_encoding.retrieved_poly import (
            capture_common_residual_bank,
            retrieved_common_residual,
        )

        torch.manual_seed(317)
        config = Qwen2Config(
            vocab_size=41,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=24,
            attention_dropout=0,
            use_cache=False,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        config._attn_implementation = "eager"
        model = build_adapter_model(
            Qwen2ForCausalLM(config), "poly2cr", ["doc_a", "doc_b"], rank=2, alpha=4
        ).eval()
        self.addCleanup(model.clear_experts)
        with torch.no_grad():
            for container in model.experts_containers:
                container.common_b.normal_(0, 0.03)
                container.residual_b.normal_(0, 0.02)
                container.selector.module_logits.normal_(0, 0.7)
        snapshot = capture_common_residual_bank(model)
        tokens = torch.tensor([[3, 5, 7, 11]])
        inputs = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}
        with torch.no_grad():
            expected = model(**inputs, task_names=["doc_a"]).logits
            with retrieved_common_residual(
                model, {"bank": snapshot}, [("bank", "doc_a")]
            ):
                actual = model(**inputs).logits
            restored = model(**inputs, task_names=["doc_a"]).logits
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(restored, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
