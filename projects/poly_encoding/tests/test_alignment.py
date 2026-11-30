"""Nontrivial checks for shared-centered Poly initialization."""

import copy
import importlib.util
import json
import unittest


HAS_BACKEND = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "transformers")
)


@unittest.skipUnless(HAS_BACKEND, "requires torch and transformers")
class CenteredInitializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cls.torch = torch
        cls.Qwen2Config = Qwen2Config
        cls.Qwen2ForCausalLM = Qwen2ForCausalLM
        cls.doc_ids = ["doc_a", "doc_b"]

    def make_models(self, count):
        from projects.poly_encoding.case_study import build_adapter_model

        torch = self.torch
        torch.manual_seed(123)
        config = self.Qwen2Config(
            vocab_size=97,
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            attention_dropout=0.0,
            use_cache=False,
        )
        config._attn_implementation = "eager"
        base = self.Qwen2ForCausalLM(config)
        other = copy.deepcopy(base)
        shared = build_adapter_model(base, "shared", self.doc_ids, rank=2, alpha=4)
        poly = build_adapter_model(other, f"poly{count}", self.doc_ids, rank=2, alpha=4)
        return shared, poly

    def batch(self):
        tokens = self.torch.tensor([[3, 7, 11, 17, 19], [5, 13, 23, 29, 31]])
        return {
            "input_ids": tokens,
            "labels": tokens.clone(),
            "attention_mask": self.torch.ones_like(tokens),
            "task_names": self.doc_ids,
        }

    def test_effective_initialization_and_first_step_gradients_match_shared(self):
        from projects.poly_encoding.alignment import (
            capture_reference_factors,
            initialize_centered_skills,
        )

        torch = self.torch
        for count in (1, 2, 3):
            with self.subTest(count=count):
                shared, poly = self.make_models(count)
                reference = capture_reference_factors(shared)
                state_before = torch.get_rng_state().clone()
                diagnostics = initialize_centered_skills(
                    poly, reference, residual_scale=1.0, seed=456
                )
                self.assertTrue(torch.equal(torch.get_rng_state(), state_before))
                json.dumps(diagnostics)
                self.assertEqual(diagnostics["n_skills"], count)
                self.assertTrue(diagnostics["reference_is_zero_B"])
                self.assertLess(
                    diagnostics["max_effective_A_relative_rms_error_vs_reference"], 1e-6
                )
                shared_layers = {
                    item.layer_name: item for item in shared.experts_containers
                }
                for container in poly.experts_containers:
                    bank = torch.stack(list(container.lora_a.values()))
                    torch.testing.assert_close(
                        bank.mean(0),
                        reference[container.layer_name]["a"],
                        atol=1e-8,
                        rtol=1e-6,
                    )
                    self.assertTrue(container.selector.module_logits.requires_grad)
                    weights = container.selector._get_weights(task_names=self.doc_ids)
                    torch.testing.assert_close(
                        weights, torch.full_like(weights, 1 / count)
                    )
                    if count > 1:
                        self.assertFalse(torch.equal(bank[0], bank[1]))
                shared.train()
                poly.train()
                shared_out = shared(**self.batch())
                poly_out = poly(**self.batch())
                torch.testing.assert_close(
                    poly_out.logits, shared_out.logits, atol=1e-7, rtol=1e-6
                )
                shared_out.loss.backward()
                poly_out.loss.backward()
                for container in poly.experts_containers:
                    expected = shared_layers[container.layer_name].lora_b["shared"].grad
                    self.assertGreater(expected.abs().sum().item(), 0)
                    for parameter in container.lora_b.values():
                        torch.testing.assert_close(
                            parameter.grad * count, expected, atol=1e-7, rtol=1e-5
                        )
                for name, parameter in poly.named_parameters():
                    if not any(
                        part in name.split(".")
                        for part in ("lora_a", "lora_b", "module_logits")
                    ):
                        self.assertFalse(parameter.requires_grad)
                        self.assertIsNone(parameter.grad)
                shared.clear_experts()
                poly.clear_experts()

    def test_nonzero_residual_allows_router_gradient_after_B_moves(self):
        from projects.poly_encoding.alignment import (
            capture_reference_factors,
            initialize_centered_skills,
        )

        torch = self.torch
        shared, poly = self.make_models(2)
        initialize_centered_skills(poly, capture_reference_factors(shared), seed=88)
        poly.train()
        optimizer = torch.optim.SGD(
            [p for p in poly.parameters() if p.requires_grad], lr=0.5
        )
        optimizer.zero_grad(set_to_none=True)
        poly(**self.batch()).loss.backward()
        initial_router_gradient = sum(
            p.grad.abs().sum().item()
            for n, p in poly.named_parameters()
            if "module_logits" in n and p.grad is not None
        )
        self.assertEqual(initial_router_gradient, 0.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        poly(**self.batch()).loss.backward()
        moved_router_gradient = sum(
            p.grad.abs().sum().item()
            for n, p in poly.named_parameters()
            if "module_logits" in n and p.grad is not None
        )
        self.assertGreater(moved_router_gradient, 1e-10)
        shared.clear_experts()
        poly.clear_experts()

    def test_nonzero_shared_B_is_preserved_for_warm_start(self):
        from projects.poly_encoding.alignment import (
            capture_reference_factors,
            initialize_centered_skills,
        )

        torch = self.torch
        shared, poly = self.make_models(2)
        with torch.no_grad():
            for container in shared.experts_containers:
                container.lora_b["shared"].fill_(0.03)
        reference = capture_reference_factors(shared)
        result = initialize_centered_skills(poly, reference, seed=87)
        self.assertFalse(result["reference_is_zero_B"])
        self.assertEqual(len(result["reference_factors_sha256"]), 64)
        shared.eval()
        poly.eval()
        with torch.no_grad():
            torch.testing.assert_close(
                poly(**self.batch()).logits,
                shared(**self.batch()).logits,
                atol=1e-7,
                rtol=1e-5,
            )
        for container in poly.experts_containers:
            for value in container.lora_b.values():
                torch.testing.assert_close(
                    value, reference[container.layer_name]["b"], atol=0, rtol=0
                )
        shared.clear_experts()
        poly.clear_experts()

    def test_zero_residual_and_invalid_input_validation(self):
        from projects.poly_encoding.alignment import (
            capture_reference_factors,
            initialize_centered_skills,
        )

        torch = self.torch
        shared, poly = self.make_models(2)
        reference = capture_reference_factors(shared)
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                initialize_centered_skills(poly, reference, residual_scale=invalid)
        with self.assertRaises(ValueError):
            initialize_centered_skills(poly, {})
        initialize_centered_skills(poly, reference, residual_scale=0)
        for container in poly.experts_containers:
            bank = list(container.lora_a.values())
            self.assertTrue(torch.equal(bank[0], bank[1]))
        with self.assertRaises(ValueError):
            capture_reference_factors(poly)
        shared.clear_experts()
        poly.clear_experts()


if __name__ == "__main__":
    unittest.main()
