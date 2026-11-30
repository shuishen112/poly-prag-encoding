"""Check the optional single-LoRA ablation without fetching a model checkpoint."""

import importlib.util
import unittest


HAS_BACKEND = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "transformers")
)


@unittest.skipUnless(HAS_BACKEND, "requires torch and transformers")
class SharedAdapterTests(unittest.TestCase):
    def test_one_shared_lora_has_no_trainable_router_and_ignores_document_id(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from projects.poly_encoding.case_study import (
            adapter_state,
            build_adapter_model,
            routing_weights,
        )

        torch.manual_seed(123)
        config = Qwen2Config(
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
        base = Qwen2ForCausalLM(config)
        doc_ids = [f"doc_{index:02d}" for index in range(10)]
        independent = build_adapter_model(base, "lora", doc_ids)
        independent_count = sum(p.numel() for p in adapter_state(independent).values())
        independent.clear_experts()
        shared = build_adapter_model(base, "shared", doc_ids)
        self.assertEqual(shared.experts_names, ["shared"])
        state = adapter_state(shared)
        self.assertFalse(any("module_logits" in name for name in state))
        self.assertEqual(sum(p.numel() for p in state.values()) * 10, independent_count)
        routing = routing_weights(shared, "shared", doc_ids)
        self.assertEqual(routing["type"], "fixed_shared_adapter")
        self.assertTrue(
            all(weights == {"shared": 1.0} for weights in routing["documents"].values())
        )

        tokens = torch.tensor([[3, 7, 11, 17, 19]])
        optimizer = torch.optim.AdamW(
            [p for p in shared.parameters() if p.requires_grad], lr=1e-3, weight_decay=0
        )
        shared.train()
        optimizer.zero_grad(set_to_none=True)
        shared(input_ids=tokens, labels=tokens, task_names=[doc_ids[0]]).loss.backward()
        optimizer.step()
        self.assertTrue(
            any(
                p.detach().abs().sum().item() > 0
                for name, p in shared.named_parameters()
                if "lora_b" in name
            )
        )
        for name, parameter in shared.named_parameters():
            if not any(part in name.split(".") for part in ("lora_a", "lora_b")):
                self.assertFalse(parameter.requires_grad, name)
                self.assertIsNone(parameter.grad, name)

        shared.eval()
        with torch.no_grad():
            first = shared(input_ids=tokens, task_names=[doc_ids[0]]).logits
            last = shared(input_ids=tokens, task_names=[doc_ids[-1]]).logits
        torch.testing.assert_close(first, last, atol=0, rtol=0)
        shared.clear_experts()


if __name__ == "__main__":
    unittest.main()
