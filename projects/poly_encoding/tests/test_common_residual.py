"""Verify common/residual Poly coordinates and the actual optimizer helpers.

Tiny random Qwen2 models keep these checks offline. The clipping test injects
large specialization gradients so a mistaken joint clip cannot pass silently.
"""

import copy
import importlib.util
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest


HAS_BACKEND = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "transformers")
)


@unittest.skipUnless(HAS_BACKEND, "requires torch and transformers")
class CommonResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cls.torch = torch
        cls.Qwen2Config = Qwen2Config
        cls.Qwen2ForCausalLM = Qwen2ForCausalLM
        cls.doc_ids = ["doc_a", "doc_b"]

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

    def batch(self, count=2):
        tokens = self.torch.tensor([[3, 7, 11, 17, 19], [5, 13, 23, 29, 31]])[:count]
        return {
            "input_ids": tokens,
            "attention_mask": self.torch.ones_like(tokens),
            "labels": tokens.clone(),
            "task_names": self.doc_ids[:count],
        }

    @staticmethod
    def layers(model):
        return {item.layer_name: item for item in model.experts_containers}

    def matching_models(self, nonzero_b=False):
        from projects.poly_encoding.alignment import capture_reference_factors
        from projects.poly_encoding.case_study import build_adapter_model
        from projects.poly_encoding.common_residual import convert_to_common_residual

        base = self.tiny_base()
        other = copy.deepcopy(base)
        shared = build_adapter_model(base, "shared", self.doc_ids, rank=2, alpha=4)
        if nonzero_b:
            generator = self.torch.Generator().manual_seed(234)
            with self.torch.no_grad():
                for container in shared.experts_containers:
                    target = container.lora_b["shared"]
                    target.copy_(
                        self.torch.randn(target.shape, generator=generator) * 0.03
                    )
        reference = capture_reference_factors(shared)
        model = build_adapter_model(other, "poly2", self.doc_ids, rank=2, alpha=4)
        diagnostics = convert_to_common_residual(
            model, reference, residual_scale=1.0, seed=456
        )
        return shared, model, reference, diagnostics

    def test_initialization_budget_freezing_and_known_document_routing(self):
        from projects.poly_encoding.case_study import adapter_state
        from projects.poly_encoding.common_residual import parameter_groups

        torch = self.torch
        shared, model, reference, _ = self.matching_models()
        groups = parameter_groups(model)
        self.assertEqual(set(groups), {"common", "residual", "router"})
        all_grouped = [parameter for group in groups.values() for parameter in group]
        self.assertEqual(
            len({id(parameter) for parameter in all_grouped}), len(all_grouped)
        )
        trainable = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        self.assertEqual(
            {id(parameter) for parameter in all_grouped},
            {id(parameter) for parameter in trainable},
        )
        shared_count = sum(value.numel() for value in adapter_state(shared).values())
        self.assertEqual(
            sum(parameter.numel() for parameter in groups["common"]), shared_count
        )
        self.assertEqual(
            sum(parameter.numel() for parameter in groups["residual"]), shared_count
        )
        self.assertGreater(sum(parameter.numel() for parameter in groups["router"]), 0)
        self.assertFalse(
            any("lora_a" in name or "lora_b" in name for name in adapter_state(model))
        )
        for name, container in self.layers(model).items():
            torch.testing.assert_close(
                container.common_a, reference[name]["a"], atol=0, rtol=0
            )
            torch.testing.assert_close(
                container.common_b, reference[name]["b"], atol=0, rtol=0
            )
            self.assertGreater(container.residual_a.abs().sum().item(), 0)
            self.assertEqual(container.residual_b.abs().sum().item(), 0)
            weights = container.selector._get_weights(task_names=self.doc_ids)
            torch.testing.assert_close(
                weights, torch.full_like(weights, 0.5), atol=0, rtol=0
            )
        model.train()
        output = model(**self.batch())
        output.loss.backward()
        allowed = {"common_a", "common_b", "residual_a", "residual_b", "module_logits"}
        for name, parameter in model.named_parameters():
            if not any(part in allowed for part in name.split(".")):
                self.assertFalse(parameter.requires_grad, name)
                self.assertIsNone(parameter.grad, name)
        invalid = self.batch()
        invalid["task_names"] = [self.doc_ids[0], "unknown_document"]
        with self.assertRaises(ValueError):
            model(**invalid)
        shared.clear_experts()
        model.clear_experts()

    def test_nonuniform_coordinate_forward_and_gradient_match_two_skill_poly(self):
        from projects.poly_encoding.case_study import build_adapter_model

        torch = self.torch
        shared, model, _, _ = self.matching_models(nonzero_b=True)
        reference_poly = build_adapter_model(
            self.tiny_base(), "poly2", self.doc_ids, rank=2, alpha=4
        )
        standard_layers = self.layers(reference_poly)
        generator = torch.Generator().manual_seed(345)
        with torch.no_grad():
            for name, coordinate in self.layers(model).items():
                coordinate.residual_b.copy_(
                    torch.randn(coordinate.residual_b.shape, generator=generator) * 0.02
                )
                standard = standard_layers[name]
                first, second = standard.expert_names
                standard.lora_a[first].copy_(
                    coordinate.common_a + coordinate.residual_a
                )
                standard.lora_a[second].copy_(
                    coordinate.common_a - coordinate.residual_a
                )
                standard.lora_b[first].copy_(
                    coordinate.common_b + coordinate.residual_b
                )
                standard.lora_b[second].copy_(
                    coordinate.common_b - coordinate.residual_b
                )
                logits = torch.randn(
                    coordinate.selector.module_logits.shape, generator=generator
                )
                coordinate.selector.module_logits.copy_(logits)
                standard.selector.module_logits.copy_(logits)
        model.train()
        reference_poly.train()
        actual = model(**self.batch())
        expected = reference_poly(**self.batch())
        torch.testing.assert_close(actual.logits, expected.logits, atol=5e-7, rtol=3e-5)
        torch.testing.assert_close(actual.loss, expected.loss, atol=1e-7, rtol=1e-6)
        actual.loss.backward()
        expected.loss.backward()
        for name, coordinate in self.layers(model).items():
            standard = standard_layers[name]
            first, second = standard.expert_names
            for suffix, bank_name in (("a", "lora_a"), ("b", "lora_b")):
                bank = getattr(standard, bank_name)
                torch.testing.assert_close(
                    getattr(coordinate, "common_" + suffix).grad,
                    bank[first].grad + bank[second].grad,
                    atol=5e-7,
                    rtol=1e-4,
                )
                torch.testing.assert_close(
                    getattr(coordinate, "residual_" + suffix).grad,
                    bank[first].grad - bank[second].grad,
                    atol=5e-7,
                    rtol=1e-4,
                )
            torch.testing.assert_close(
                coordinate.selector.module_logits.grad,
                standard.selector.module_logits.grad,
                atol=5e-7,
                rtol=1e-4,
            )
        shared.clear_experts()
        model.clear_experts()
        reference_poly.clear_experts()

    def test_common_clipped_adam_is_isolated_from_huge_specialization_gradients(self):
        from projects.poly_encoding.case_study import (
            build_common_residual_optimizer,
            clip_common_residual_gradients,
        )

        torch = self.torch
        shared, model, _, _ = self.matching_models(nonzero_b=True)
        shared_parameters = [
            parameter for parameter in shared.parameters() if parameter.requires_grad
        ]
        shared_optimizer = torch.optim.AdamW(
            shared_parameters,
            lr=3e-4,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
        )
        optimizer, groups = build_common_residual_optimizer(
            model, SimpleNamespace(lr=3e-4, residual_lr=None, router_lr=None)
        )
        common_group = (
            next(
                group
                for group in optimizer.param_groups
                if group.get("name") == "common"
            )
            if any(group.get("name") == "common" for group in optimizer.param_groups)
            else optimizer.param_groups[0]
        )
        self.assertEqual(common_group["lr"], 3e-4)
        self.assertEqual(common_group["betas"], (0.9, 0.999))
        self.assertEqual(common_group["eps"], 1e-8)
        self.assertEqual(common_group["weight_decay"], 0.0)
        shared_layers = self.layers(shared)
        shared.train()
        model.train()
        for _ in range(3):
            # Keep q=0 as the algebraic shared control, while all specialization
            # parameters remain in their real optimizer/clipping groups.
            with torch.no_grad():
                for container in model.experts_containers:
                    container.selector.module_logits.zero_()
            shared_optimizer.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
            shared_output = shared(**self.batch(count=1))
            model_output = model(**self.batch(count=1))
            torch.testing.assert_close(
                model_output.logits, shared_output.logits, atol=5e-7, rtol=3e-5
            )
            # Force common clipping to activate, independent of tiny-model scale.
            (shared_output.loss * 1e6).backward()
            (model_output.loss * 1e6).backward()
            for parameter in groups["residual"] + groups["router"]:
                parameter.grad = torch.full_like(parameter, 1e8)
            shared_norm = torch.nn.utils.clip_grad_norm_(shared_parameters, 1.0)
            diagnostics = clip_common_residual_gradients(groups, max_norm=1.0)
            self.assertGreater(shared_norm.item(), 1.0)
            self.assertGreater(diagnostics["specialization_grad_norm_before_clip"], 1e7)
            self.assertAlmostEqual(
                diagnostics["common_grad_norm_before_clip"],
                shared_norm.item(),
                delta=1e-3,
            )
            for name, container in self.layers(model).items():
                for suffix, shared_bank in (("a", "lora_a"), ("b", "lora_b")):
                    actual = getattr(container, "common_" + suffix)
                    expected = getattr(shared_layers[name], shared_bank)["shared"]
                    torch.testing.assert_close(
                        actual.grad, expected.grad, atol=1e-6, rtol=1e-4
                    )
            shared_optimizer.step()
            optimizer.step()
            for name, container in self.layers(model).items():
                for suffix, shared_bank in (("a", "lora_a"), ("b", "lora_b")):
                    actual = getattr(container, "common_" + suffix)
                    expected = getattr(shared_layers[name], shared_bank)["shared"]
                    torch.testing.assert_close(actual, expected, atol=5e-7, rtol=1e-4)
                    for state in ("exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(
                            optimizer.state[actual][state],
                            shared_optimizer.state[expected][state],
                            atol=1e-7,
                            rtol=1e-4,
                        )
        shared.clear_experts()
        model.clear_experts()

    def test_cold_common_gradient_is_unscaled_and_router_learns_after_B_moves(self):
        from projects.poly_encoding.case_study import (
            build_common_residual_optimizer,
            clip_common_residual_gradients,
        )

        torch = self.torch
        shared, model, _, _ = self.matching_models()
        shared.train()
        model.train()
        shared(**self.batch(count=1)).loss.backward()
        optimizer, groups = build_common_residual_optimizer(
            model, SimpleNamespace(lr=3e-4, residual_lr=None, router_lr=None)
        )
        optimizer.zero_grad(set_to_none=True)
        model(**self.batch(count=1)).loss.backward()
        for name, container in self.layers(model).items():
            torch.testing.assert_close(
                container.common_b.grad,
                self.layers(shared)[name].lora_b["shared"].grad,
                atol=1e-7,
                rtol=1e-5,
            )
        self.assertEqual(
            sum(parameter.grad.abs().sum().item() for parameter in groups["router"]),
            0.0,
        )
        clip_common_residual_gradients(groups, max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        model(**self.batch(count=1)).loss.backward()
        router_gradient = sum(
            parameter.grad.abs().sum().item() for parameter in groups["router"]
        )
        self.assertGreater(router_gradient, 1e-12)
        shared.clear_experts()
        model.clear_experts()

    def test_checkpoint_roundtrip_and_cleanup(self):
        from projects.poly_encoding.case_study import (
            adapter_state,
            restore_adapter_checkpoint,
        )

        torch = self.torch
        shared, model, _, _ = self.matching_models(nonzero_b=True)
        model.eval()
        with torch.no_grad():
            for container in model.experts_containers:
                container.selector.module_logits[0].copy_(torch.tensor([0.6, -0.4]))
                container.residual_b.fill_(0.01)
            expected = model(**self.batch()).logits
        state = adapter_state(model)
        self.assertTrue(state)
        self.assertTrue(any("common_a" in name for name in state))
        self.assertTrue(any("residual_b" in name for name in state))
        self.assertFalse(any("lora_a" in name or "lora_b" in name for name in state))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            torch.save(
                {
                    "state_dict": state,
                    "method": "poly2cr",
                    "doc_ids": self.doc_ids,
                    "model": "random-tiny-qwen2",
                    "rank": 2,
                    "alpha": 4,
                    "dataset_sha256": "fixture-hash",
                },
                path,
            )
            restored = restore_adapter_checkpoint(
                self.tiny_base(), path, expected_dataset_sha256="fixture-hash"
            )
            restored.eval()
            with torch.no_grad():
                actual = restored(**self.batch()).logits
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            base = restored.model
            restored.clear_experts()
            self.assertFalse(
                any(hasattr(module, "common_a") for module in base.modules())
            )
        shared.clear_experts()
        model.clear_experts()


if __name__ == "__main__":
    unittest.main()
