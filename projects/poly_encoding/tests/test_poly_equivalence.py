"""Check that Poly contains shared LoRA as a functional and gradient-level case.

The tests copy tensors explicitly: a common seed alone is not a guarantee of
matching initialization across different constructors or CPU/CUDA RNG streams.
All models are tiny, random, float32 Qwen2 instances; no download is required.
"""

import copy
import importlib.util
import unittest


HAS_BACKEND = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "transformers")
)


@unittest.skipUnless(HAS_BACKEND, "requires torch and transformers")
class PolyEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cls.torch = torch
        cls.Qwen2Config = Qwen2Config
        cls.Qwen2ForCausalLM = Qwen2ForCausalLM
        cls.doc_ids = [f"doc_{index:02d}" for index in range(10)]

    def tiny_base(self):
        self.torch.manual_seed(123)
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
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        config._attn_implementation = "eager"
        return self.Qwen2ForCausalLM(config)

    def batch(self):
        tokens = self.torch.tensor([[3, 7, 11, 17, 19], [5, 13, 23, 29, 31]])
        return {
            "input_ids": tokens,
            "attention_mask": self.torch.ones_like(tokens),
            "labels": tokens.clone(),
            "task_names": [self.doc_ids[0], self.doc_ids[-1]],
        }

    @staticmethod
    def containers(model):
        return {
            container.layer_name: container for container in model.experts_containers
        }

    def matching_models(self, skill_count, freeze_router=False):
        from projects.poly_encoding.case_study import build_adapter_model

        base = self.tiny_base()
        other_base = copy.deepcopy(base)
        shared = build_adapter_model(base, "shared", self.doc_ids, rank=2, alpha=4)
        poly = build_adapter_model(
            other_base, f"poly{skill_count}", self.doc_ids, rank=2, alpha=4
        )
        shared_layers, poly_layers = self.containers(shared), self.containers(poly)
        self.assertEqual(set(shared_layers), set(poly_layers))
        generator = self.torch.Generator().manual_seed(987)
        with self.torch.no_grad():
            for layer_name, shared_layer in shared_layers.items():
                for factor in ("lora_a", "lora_b"):
                    # Nonzero B is essential: the default zero-B no-op would hide
                    # a faulty scaling or mixing implementation completely.
                    source = getattr(shared_layer, factor)["shared"]
                    source.copy_(
                        self.torch.randn(source.shape, generator=generator) * 0.03
                    )
                    for destination in getattr(
                        poly_layers[layer_name], factor
                    ).values():
                        destination.copy_(source)
            for name, parameter in poly.named_parameters():
                if "module_logits" in name.split("."):
                    parameter.zero_()
                    if freeze_router:
                        parameter.requires_grad_(False)
        shared.train()
        poly.train()
        return shared, poly

    def assert_factors_close(self, shared, poly):
        torch = self.torch
        shared_layers, poly_layers = self.containers(shared), self.containers(poly)
        for layer_name, shared_layer in shared_layers.items():
            for factor in ("lora_a", "lora_b"):
                expected = getattr(shared_layer, factor)["shared"]
                for actual in getattr(poly_layers[layer_name], factor).values():
                    torch.testing.assert_close(
                        actual,
                        expected,
                        atol=5e-7,
                        rtol=1e-4,
                        msg=lambda message: f"{layer_name}.{factor}: {message}",
                    )

    def assert_forward_backward_equivalent(self, shared, poly, skill_count):
        torch = self.torch
        shared_output = shared(**self.batch())
        poly_output = poly(**self.batch())
        torch.testing.assert_close(
            poly_output.logits, shared_output.logits, atol=5e-7, rtol=3e-5
        )
        torch.testing.assert_close(
            poly_output.loss, shared_output.loss, atol=1e-7, rtol=1e-6
        )
        shared_output.loss.backward()
        poly_output.loss.backward()
        shared_layers, poly_layers = self.containers(shared), self.containers(poly)
        gradient_magnitude = 0.0
        for layer_name, shared_layer in shared_layers.items():
            for factor in ("lora_a", "lora_b"):
                expected = getattr(shared_layer, factor)["shared"].grad
                self.assertIsNotNone(expected)
                gradient_magnitude += expected.abs().sum().item()
                for actual in getattr(poly_layers[layer_name], factor).values():
                    self.assertIsNotNone(actual.grad)
                    # For uniform frozen routing each skill receives 1/K of the
                    # shared-factor gradient, despite the same effective output.
                    torch.testing.assert_close(
                        actual.grad * skill_count,
                        expected,
                        atol=5e-7,
                        rtol=1e-4,
                        msg=lambda message: f"{layer_name}.{factor} gradient: {message}",
                    )
        self.assertGreater(gradient_magnitude, 1e-5)
        for model in (shared, poly):
            for name, parameter in model.named_parameters():
                if not any(
                    part in name.split(".")
                    for part in ("lora_a", "lora_b", "module_logits")
                ):
                    self.assertFalse(parameter.requires_grad, name)
                    self.assertIsNone(parameter.grad, name)

    def test_poly1_matches_shared_forward_gradients_and_clipped_adam_steps(self):
        torch = self.torch
        shared, poly = self.matching_models(1)
        optimizers = [
            torch.optim.AdamW(
                [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ],
                lr=3e-4,
                weight_decay=0.0,
            )
            for model in (shared, poly)
        ]
        for _ in range(3):
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            self.assert_forward_backward_equivalent(shared, poly, 1)
            for name, parameter in poly.named_parameters():
                if "module_logits" in name.split("."):
                    self.assertIsNotNone(parameter.grad)
                    self.assertLess(parameter.grad.abs().max().item(), 1e-7)
            for model, optimizer in zip((shared, poly), optimizers):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
            self.assert_factors_close(shared, poly)
        shared.clear_experts()
        poly.clear_experts()

    def test_poly2_and_poly3_contain_shared_with_correct_gradient_and_sgd_scaling(self):
        torch = self.torch
        for skill_count in (2, 3):
            with self.subTest(skill_count=skill_count):
                shared, poly = self.matching_models(skill_count, freeze_router=True)
                # SGD with K times the skill LR exactly compensates each skill's
                # 1/K gradient. Do not use clipping/Adam in this algebraic control:
                # their norm/epsilon behavior adds separate optimization effects.
                shared_optimizer = torch.optim.SGD(
                    [p for p in shared.parameters() if p.requires_grad], lr=0.01
                )
                poly_optimizer = torch.optim.SGD(
                    [p for p in poly.parameters() if p.requires_grad],
                    lr=0.01 * skill_count,
                )
                for _ in range(2):
                    shared_optimizer.zero_grad(set_to_none=True)
                    poly_optimizer.zero_grad(set_to_none=True)
                    self.assert_forward_backward_equivalent(shared, poly, skill_count)
                    shared_optimizer.step()
                    poly_optimizer.step()
                    self.assert_factors_close(shared, poly)
                shared.clear_experts()
                poly.clear_experts()


if __name__ == "__main__":
    unittest.main()
