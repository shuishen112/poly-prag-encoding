"""Verify PopQA's PEFT initialization and AdamW alignment without downloads.

The shared-only control freezes specialization and compares the actual PEFT
and common/residual implementations on the same tiny random Qwen backbone.
The checkpoint check exercises active specialization and exact retrieval sums.
"""

import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest


HAS_BACKEND = all(
    importlib.util.find_spec(name) is not None
    for name in ("torch", "transformers", "peft", "safetensors")
)


@unittest.skipUnless(HAS_BACKEND, "requires torch, transformers, peft, safetensors")
class PopQAAlignmentTests(unittest.TestCase):
    def setUp(self):
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from projects.poly_encoding.popqa_study import build_popqa_poly

        self.torch = torch
        torch.manual_seed(482)
        config = Qwen2Config(
            vocab_size=53,
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            attention_dropout=0,
            use_cache=False,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        config._attn_implementation = "eager"
        self.pristine = Qwen2ForCausalLM(config)
        self.peft = get_peft_model(
            copy.deepcopy(self.pristine),
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                target_modules=["down_proj", "gate_proj", "up_proj"],
                r=2,
                lora_alpha=32,
                lora_dropout=0,
                inference_mode=False,
            ),
        )
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.initial_adapter = Path(self.directory.name) / "peft_initial"
        self.peft.save_pretrained(self.initial_adapter, safe_serialization=True)
        self.doc_ids = ["q0000_p0", "q0001_p2"]
        self.poly, self.initialization = build_popqa_poly(
            copy.deepcopy(self.pristine),
            self.doc_ids,
            self.initial_adapter,
            seed=42,
            rank=2,
            alpha=32,
        )
        self.addCleanup(self.poly.clear_experts)

    def batch(self, step=0):
        torch = self.torch
        rows = [[3, 5, 7, 11, 0, 0], [13, 17, 19, 23, 29, 0]]
        tokens = torch.tensor([rows[step % len(rows)]])
        attention_mask = (tokens != 0).long()
        labels = tokens.clone()
        labels[attention_mask == 0] = -100
        return {
            "input_ids": tokens,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def matching_layers(self):
        peft_base = self.peft.get_base_model()
        return [
            (
                container,
                peft_base.get_submodule(container.layer_name),
            )
            for container in self.poly.experts_containers
        ]

    def assert_common_matches_peft(self, *, atol=0, rtol=0):
        for container, peft_layer in self.matching_layers():
            for common_key, peft_key in (
                ("common_a", "lora_A"), ("common_b", "lora_B"),
            ):
                self.torch.testing.assert_close(
                    getattr(container, common_key),
                    getattr(peft_layer, peft_key)["default"].weight.T,
                    atol=atol,
                    rtol=rtol,
                    msg=f"PEFT orientation/alignment differs at {container.layer_name}",
                )

    def test_cold_initial_factors_logits_and_loss_match_peft(self):
        torch = self.torch
        self.peft.eval()
        self.poly.eval()
        self.assert_common_matches_peft()
        self.assertEqual(len(self.matching_layers()), 3)
        for container in self.poly.experts_containers:
            weights = container.selector._get_weights(task_names=self.doc_ids)
            torch.testing.assert_close(weights, torch.full_like(weights, 0.5))
            self.assertEqual(container.common_b.abs().sum().item(), 0)
            self.assertEqual(container.residual_b.abs().sum().item(), 0)
            self.assertGreater(container.residual_a.abs().sum().item(), 0)
            self.assertEqual(container.scaling, 16)
        for index, doc_id in enumerate(self.doc_ids):
            with torch.no_grad():
                expected = self.peft(**self.batch(index))
                actual = self.poly(**self.batch(index), task_names=[doc_id])
            torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
            torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)

    def test_builder_pins_highest_precision_after_mttl_imports(self):
        from projects.poly_encoding.popqa_study import build_popqa_poly

        torch = self.torch
        previous = torch.get_float32_matmul_precision()
        model = None
        try:
            # MTTL's base_model module sets this to high at import. An existing
            # import or ambient process setting must not change this protocol.
            torch.set_float32_matmul_precision("high")
            model, _ = build_popqa_poly(
                copy.deepcopy(self.pristine),
                self.doc_ids,
                self.initial_adapter,
                seed=42,
                rank=2,
                alpha=32,
            )
            self.assertEqual(torch.get_float32_matmul_precision(), "highest")
        finally:
            if model is not None:
                model.clear_experts()
            torch.set_float32_matmul_precision(previous)

    def test_frozen_specialization_matches_peft_adamw_steps_and_moments(self):
        torch = self.torch
        from projects.poly_encoding.common_residual import parameter_groups

        groups = parameter_groups(self.poly)
        specialization = [*groups["residual"], *groups["router"]]
        frozen_values = [value.detach().clone() for value in specialization]
        for parameter in specialization:
            parameter.requires_grad_(False)
        peft_parameters = [p for p in self.peft.parameters() if p.requires_grad]
        self.assertEqual(
            sum(value.numel() for value in groups["common"]),
            sum(value.numel() for value in peft_parameters),
        )
        # These are the author's actual torch.optim.AdamW defaults; no clipping.
        peft_optimizer = torch.optim.AdamW(peft_parameters, lr=3e-4)
        poly_optimizer = torch.optim.AdamW(groups["common"], lr=3e-4)
        for optimizer in (peft_optimizer, poly_optimizer):
            self.assertEqual(optimizer.defaults["weight_decay"], 0.01)
            self.assertEqual(optimizer.defaults["betas"], (0.9, 0.999))
            self.assertEqual(optimizer.defaults["eps"], 1e-8)
        self.peft.train()
        self.poly.train()
        for step in range(4):
            peft_optimizer.zero_grad()
            poly_optimizer.zero_grad()
            expected = self.peft(**self.batch(step))
            actual = self.poly(
                **self.batch(step), task_names=[self.doc_ids[step % 2]]
            )
            torch.testing.assert_close(
                actual.loss, expected.loss, rtol=2e-6, atol=2e-7
            )
            expected.loss.backward()
            actual.loss.backward()
            peft_optimizer.step()
            poly_optimizer.step()
            self.assert_common_matches_peft(atol=5e-7, rtol=2e-5)
            for container, peft_layer in self.matching_layers():
                for common_key, peft_key in (
                    ("common_a", "lora_A"),
                    ("common_b", "lora_B"),
                ):
                    common = getattr(container, common_key)
                    peft_parameter = getattr(peft_layer, peft_key)["default"].weight
                    common_state = poly_optimizer.state[common]
                    peft_state = peft_optimizer.state[peft_parameter]
                    self.assertEqual(common_state["step"].item(), step + 1)
                    for moment in ("exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(
                            common_state[moment],
                            peft_state[moment].T,
                            rtol=3e-5,
                            atol=2e-8,
                        )
        for parameter, before in zip(specialization, frozen_values):
            torch.testing.assert_close(parameter, before, atol=0, rtol=0)
            self.assertIsNone(parameter.grad)

    def test_active_checkpoint_restore_and_retrieved_generation(self):
        torch = self.torch
        from projects.poly_encoding.case_study import (
            adapter_state,
            restore_adapter_checkpoint,
        )
        from projects.poly_encoding.retrieved_poly import (
            capture_common_residual_bank,
            retrieved_common_residual,
        )

        # Nonzero B/residual factors and distinct routes make omission of saved
        # specialization observable in both logits and the merged adapter.
        generator = torch.Generator().manual_seed(675)
        with torch.no_grad():
            for container in self.poly.experts_containers:
                for name, scale in (("common_b", 0.02), ("residual_b", 0.03)):
                    parameter = getattr(container, name)
                    parameter.copy_(
                        torch.randn(parameter.shape, generator=generator) * scale
                    )
                logits = container.selector.module_logits
                logits.copy_(torch.randn(logits.shape, generator=generator) * 0.8)
        self.poly.eval()
        checkpoint_path = Path(self.directory.name) / "adapter.pt"
        saved_state = adapter_state(self.poly)
        torch.save(
            {
                "method": "poly2cr",
                "rank": 2,
                "alpha": 32.0,
                "doc_ids": self.doc_ids,
                "state_dict": saved_state,
                "dataset_sha256": "tiny-popqa-fixture",
                "model": "offline-tiny-qwen",
                "poly_residual_scale": 1.0,
                "initialization_seed": 42,
            },
            checkpoint_path,
        )
        restored = restore_adapter_checkpoint(
            copy.deepcopy(self.pristine),
            checkpoint_path,
            expected_dataset_sha256="tiny-popqa-fixture",
        ).eval()
        self.addCleanup(restored.clear_experts)
        actual_state = adapter_state(restored)
        self.assertEqual(set(actual_state), set(saved_state))
        for name in saved_state:
            torch.testing.assert_close(
                actual_state[name], saved_state[name], atol=0, rtol=0
            )
        inputs = {
            "input_ids": torch.tensor([[3, 5, 7, 11]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
        }
        original_bank = capture_common_residual_bank(self.poly)
        restored_bank = capture_common_residual_bank(restored)
        retrieval = [("bank", self.doc_ids[0]), ("bank", self.doc_ids[1])]
        with torch.no_grad():
            native_before = restored(**inputs, task_names=[self.doc_ids[0]]).logits
            for model, bank in (
                (self.poly, original_bank),
                (restored, restored_bank),
            ):
                with retrieved_common_residual(model, {"bank": bank}, retrieval):
                    logits = model(**inputs).logits
                    generated = model.generate(
                        **inputs,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=4,
                        pad_token_id=0,
                        eos_token_id=2,
                    )
                if model is self.poly:
                    expected_logits, expected_generated = logits, generated
                else:
                    torch.testing.assert_close(logits, expected_logits, atol=0, rtol=0)
                    torch.testing.assert_close(
                        generated, expected_generated, atol=0, rtol=0
                    )
            native_after = restored(**inputs, task_names=[self.doc_ids[0]]).logits
        torch.testing.assert_close(native_after, native_before, atol=0, rtol=0)
        for name, value in adapter_state(restored).items():
            torch.testing.assert_close(value, saved_state[name], atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "dataset SHA256"):
            restore_adapter_checkpoint(
                copy.deepcopy(self.pristine),
                checkpoint_path,
                expected_dataset_sha256="different-corpus",
            )


if __name__ == "__main__":
    unittest.main()
