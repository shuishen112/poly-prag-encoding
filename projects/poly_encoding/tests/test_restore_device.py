"""Regression for restoring a CPU-saved Poly router onto a GPU backbone."""

import importlib.util
from pathlib import Path
import tempfile
import unittest


HAS_BACKEND = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "transformers")
)


@unittest.skipUnless(HAS_BACKEND, "requires torch and transformers")
class RestoreDeviceTests(unittest.TestCase):
    def test_cpu_checkpoint_restores_router_to_cuda_backbone(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from projects.poly_encoding.case_study import (
            adapter_state,
            build_adapter_model,
            restore_adapter_checkpoint,
        )

        if not torch.cuda.is_available():
            self.skipTest("requires a CUDA device")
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
        doc_ids = [f"doc_{index:02d}" for index in range(10)]
        model = build_adapter_model(Qwen2ForCausalLM(config), "poly2", doc_ids)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            torch.save(
                {
                    "state_dict": adapter_state(model),
                    "method": "poly2",
                    "doc_ids": doc_ids,
                    "model": "tiny-random-qwen2",
                    "rank": 2,
                    "alpha": 32,
                    "dataset_sha256": "test-fixture",
                },
                path,
            )
            restored = restore_adapter_checkpoint(
                Qwen2ForCausalLM(config).cuda(), path, "test-fixture"
            )
        self.assertTrue(all(parameter.is_cuda for parameter in restored.parameters()))
        self.assertTrue(
            any(
                "module_logits" in name and parameter.is_cuda
                for name, parameter in restored.named_parameters()
            )
        )
        tokens = torch.tensor([[3, 7, 11, 17, 19]], device="cuda")
        restored.eval()
        with torch.no_grad():
            output = restored(input_ids=tokens, labels=tokens, task_names=[doc_ids[0]])
        self.assertTrue(torch.isfinite(output.loss))


if __name__ == "__main__":
    unittest.main()
