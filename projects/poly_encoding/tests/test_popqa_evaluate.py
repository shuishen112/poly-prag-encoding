"""Check the inference-only positional-call bridge used by official predict()."""

import importlib.util
import unittest


HAS_BACKEND = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "transformers")
)


@unittest.skipUnless(HAS_BACKEND, "requires torch and transformers")
class PopQAEvaluateCompatibilityTests(unittest.TestCase):
    def test_positional_and_native_keyword_generate_identical_tokens(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from projects.poly_encoding.case_study import build_adapter_model
        from projects.poly_encoding.popqa_evaluate import positional_generate_compat
        from projects.poly_encoding.retrieved_poly import (
            capture_common_residual_bank,
            retrieved_common_residual,
        )

        previous_precision = torch.get_float32_matmul_precision()
        self.addCleanup(torch.set_float32_matmul_precision, previous_precision)
        torch.manual_seed(173)
        config = Qwen2Config(
            vocab_size=47,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            attention_dropout=0,
            use_cache=True,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        config._attn_implementation = "eager"
        model = build_adapter_model(
            Qwen2ForCausalLM(config),
            "poly2cr",
            ["doc_a", "doc_b"],
            rank=2,
            alpha=32,
        ).eval()
        self.addCleanup(model.clear_experts)
        torch.set_float32_matmul_precision("highest")
        with torch.no_grad():
            for container in model.experts_containers:
                container.common_b.normal_(0, 0.02)
                container.residual_b.normal_(0, 0.01)
                container.selector.module_logits.normal_(0, 0.8)
        state_before = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
        bank = capture_common_residual_bank(model)
        input_ids = torch.tensor([[3, 5, 7, 11]])
        generation = {
            "attention_mask": torch.ones_like(input_ids),
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": 4,
            "pad_token_id": 0,
            "eos_token_id": 2,
            # Match official utils.predict(), which reads output.sequences.
            "return_dict_in_generate": True,
        }
        retrieval = [("bank", "doc_a"), ("bank", "doc_b"), ("bank", "doc_a")]
        with torch.no_grad(), retrieved_common_residual(
            model, {"bank": bank}, retrieval
        ):
            native = model.generate(input_ids=input_ids, **generation)
            with positional_generate_compat():
                positional = model.generate(input_ids, **generation)
                keyword = model.generate(input_ids=input_ids, **generation)
            restored_native = model.generate(input_ids=input_ids, **generation)
        for output in (positional, keyword, restored_native):
            torch.testing.assert_close(
                output.sequences, native.sequences, rtol=0, atol=0
            )
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, state_before[name], rtol=0, atol=0)
        self.assertFalse(model.training)

    def test_invalid_positional_arguments_are_rejected_before_model_execution(self):
        import torch
        from mttl.models.base_model import BaseExpertModel
        from projects.poly_encoding.popqa_evaluate import positional_generate_compat

        original = BaseExpertModel.generate
        tokens = torch.tensor([[3, 5]])
        with positional_generate_compat():
            # An ordinary object ensures neither invalid call reaches the
            # decorated model body, which would otherwise need real attributes.
            with self.assertRaises(TypeError):
                BaseExpertModel.generate(object(), tokens, tokens)
            with self.assertRaises(TypeError):
                BaseExpertModel.generate(object(), tokens, input_ids=tokens)
        self.assertIs(BaseExpertModel.generate, original)

    def test_exception_restores_exact_original_class_method(self):
        from mttl.models.base_model import BaseExpertModel
        from projects.poly_encoding.popqa_evaluate import positional_generate_compat

        original = BaseExpertModel.generate
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            with positional_generate_compat():
                self.assertIsNot(BaseExpertModel.generate, original)
                raise RuntimeError("inference failed")
        self.assertIs(BaseExpertModel.generate, original)


if __name__ == "__main__":
    unittest.main()
