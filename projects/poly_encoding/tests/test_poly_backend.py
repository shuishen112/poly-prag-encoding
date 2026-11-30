"""Offline integration checks; random tiny models never contact Hugging Face.

Run from the repository root with::

    python -m unittest discover -s projects/poly_encoding/tests -v
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path


HAS_BACKEND = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "transformers")
)


@unittest.skipUnless(HAS_BACKEND, "requires torch and transformers")
class PolyBackendTests(unittest.TestCase):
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
    def is_adapter(name):
        return any(part in name for part in ("lora_a", "lora_b", "module_logits"))

    def make_model(self, bank_size):
        from projects.poly_encoding.case_study import build_adapter_model

        return build_adapter_model(self.tiny_base(), f"poly{bank_size}", self.doc_ids)

    def test_two_and_three_module_banks_route_mixed_documents_and_backpropagate(self):
        from mttl.models.containers.selectors.poly_selector import PolySelector

        torch = self.torch
        for bank_size in (2, 3):
            with self.subTest(bank_size=bank_size):
                model = self.make_model(bank_size)
                self.assertEqual(model.moe_num_experts, bank_size)
                self.assertTrue(model.experts_containers)
                self.assertTrue(
                    all(".mlp." in item.layer_name for item in model.experts_containers)
                )
                routers = [m for m in model.modules() if isinstance(m, PolySelector)]
                self.assertTrue(routers)
                for router in routers:
                    self.assertEqual(router.n_tasks, 10)
                    weights = router._get_weights(task_names=self.doc_ids)
                    self.assertEqual(tuple(weights.shape), (10, 1, bank_size))
                    torch.testing.assert_close(
                        weights.sum(-1), torch.ones(10, 1), atol=1e-5, rtol=1e-5
                    )

                # B starts at zero, so first check the initial adapter is a no-op.
                model.eval()
                with torch.no_grad():
                    initial = model(**self.batch()).logits
                    model.disable_modifiers()
                    baseline = model(**self.batch()).logits
                    model.enable_modifiers()
                torch.testing.assert_close(initial, baseline, atol=0, rtol=0)

                # Router gradients are legitimately zero at B=0. Test after B moves.
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        if "lora_b" in name:
                            parameter.normal_(mean=0.0, std=0.02)
                model.train()
                outputs = model(**self.batch())
                self.assertTrue(torch.isfinite(outputs.loss))
                outputs.loss.backward()
                router_grad = sum(
                    parameter.grad.abs().sum().item()
                    for name, parameter in model.named_parameters()
                    if "module_logits" in name and parameter.grad is not None
                )
                self.assertGreater(router_grad, 0)
                for name, parameter in model.named_parameters():
                    if self.is_adapter(name):
                        self.assertTrue(parameter.requires_grad, name)
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    else:
                        self.assertFalse(parameter.requires_grad, name)
                        self.assertIsNone(parameter.grad, name)

                model.eval()
                bad_batch = self.batch()
                bad_batch["task_names"] = [self.doc_ids[0], "unknown_document"]
                with self.assertRaises(ValueError):
                    model(**bad_batch)

    def test_poly_factor_mixing_differs_from_sum_of_lora_updates(self):
        from mttl.models.modifiers.lora import SkilledLoRA, SkilledLoRAConfig

        torch = self.torch
        torch.manual_seed(99)
        layer = torch.nn.Linear(4, 3, bias=False)
        skill = SkilledLoRA(
            SkilledLoRAConfig(n_skills=2, n_splits=1, lora_rank=2, lora_alpha=4),
            layer,
        )
        with torch.no_grad():
            skill.lora_a.normal_()
            skill.lora_b.normal_()
        inputs = torch.randn(2, 5, 4)
        weights = torch.tensor([[0.2, 0.8], [0.7, 0.3]])
        a = torch.einsum("be,eqdr->bqdr", weights, skill.lora_a).flatten(1, 2)
        b = torch.einsum("be,erqd->brqd", weights, skill.lora_b).flatten(2, 3)
        expected = layer(inputs) + inputs.bmm(a).bmm(b) * skill.scaling
        actual = SkilledLoRA.parallel_linear_weighted_forward(
            inputs, [skill], weights, ["batch", "experts"], merge_after=False
        )
        torch.testing.assert_close(actual, expected)
        delta_sum = SkilledLoRA.parallel_linear_weighted_forward(
            inputs, [skill], weights, ["batch", "experts"], merge_after=True
        )
        expected_delta_sum = layer(inputs) + torch.einsum(
            "bld,edr,ero,be->blo",
            inputs,
            skill.lora_a[:, 0],
            skill.lora_b[:, :, 0],
            weights,
        ) * skill.scaling
        torch.testing.assert_close(delta_sum, expected_delta_sum)
        self.assertFalse(torch.allclose(actual, delta_sum))

    def test_independent_baseline_updates_only_selected_document(self):
        from projects.poly_encoding.case_study import adapter_state, build_adapter_model

        torch = self.torch
        model = build_adapter_model(self.tiny_base(), "lora", self.doc_ids)
        self.assertEqual(len(model.experts_names), 10)
        before = adapter_state(model)
        self.assertTrue(before)
        self.assertTrue(all(self.is_adapter(name) for name in before))
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=0.01, weight_decay=0
        )
        batch = {key: value[:1] for key, value in self.batch().items()}
        optimizer.zero_grad(set_to_none=True)
        model(**batch).loss.backward()
        for name, parameter in model.named_parameters():
            if self.is_adapter(name) and self.doc_ids[0] not in name.split("."):
                self.assertIsNone(parameter.grad, name)
            elif not self.is_adapter(name):
                self.assertIsNone(parameter.grad, name)
        optimizer.step()
        after = adapter_state(model)
        changed = [name for name in before if not torch.equal(before[name], after[name])]
        self.assertTrue(changed)
        self.assertTrue(all(self.doc_ids[0] in name.split(".") for name in changed))
        independent_size = sum(tensor.numel() for tensor in after.values())
        poly_size = sum(tensor.numel() for tensor in adapter_state(self.make_model(3)).values())
        self.assertLess(poly_size, independent_size)

    def test_adapter_checkpoint_roundtrip_excludes_backbone(self):
        from projects.poly_encoding.case_study import (
            adapter_state,
            restore_adapter_checkpoint,
        )

        torch = self.torch
        model = self.make_model(2)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "lora_b" in name:
                    parameter.normal_(mean=0.0, std=0.03)
        model.eval()
        with torch.no_grad():
            expected = model(**self.batch()).logits
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            state = adapter_state(model)
            self.assertTrue(state)
            self.assertTrue(all(self.is_adapter(name) for name in state))
            torch.save(
                {
                    "state_dict": state,
                    "method": "poly2",
                    "doc_ids": self.doc_ids,
                    "model": "random-tiny-qwen2",
                    "rank": 2,
                    "alpha": 32,
                    "dataset_sha256": "fixture-hash",
                },
                path,
            )
            # The backbone is deterministically initialized; no download is needed.
            restored = restore_adapter_checkpoint(
                self.tiny_base(), path, expected_dataset_sha256="fixture-hash"
            )
            restored.eval()
            with torch.no_grad():
                actual = restored(**self.batch()).logits
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            with self.assertRaises(ValueError):
                restore_adapter_checkpoint(
                    self.tiny_base(), path, expected_dataset_sha256="different-hash"
                )


if __name__ == "__main__":
    unittest.main()
