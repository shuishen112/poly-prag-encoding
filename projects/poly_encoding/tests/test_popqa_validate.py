"""Audit edge cases that could falsely mark an incomplete/misaligned run valid."""

import importlib.util
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

from projects.poly_encoding.popqa_validate import (
    VerificationFailure,
    _require_files,
    content_hash,
    router_diagnostics,
    safetensors_inventory,
    tokenized_occurrence,
)


class PopQAValidationTests(unittest.TestCase):
    def test_nonpadding_hash_keeps_real_zero_ids_and_applies_truncation(self):
        class TrainingData:
            def __init__(self, rows, tokenizer, max_length):
                self.rows = []
                for row in rows:
                    row = row[:max_length]
                    size = len(row)
                    self.rows.append({
                        "input_ids": row + [0] * (max_length - size),
                        "labels": row + [-100] * (max_length - size),
                        "attention_mask": [1] * size + [0] * (max_length - size),
                    })

            def __getitem__(self, index):
                return self.rows[index]

        encode = SimpleNamespace(
            get_train_data=lambda *args: [[1, 0, 2], [3] * 3002],
            TrainingData=TrainingData,
        )
        result = tokenized_occurrence(encode, object(), {"passage": "test"})
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["nonpadding_tokens"], 3003)
        self.assertEqual(result["causal_lm_target_tokens"], 3001)
        self.assertEqual(result["truncated_rows"], 1)
        self.assertEqual(result["original_tokens_before_truncation"], 3005)
        self.assertEqual(
            result["nonpadding_token_ids_sha256"],
            content_hash([[1, 0, 2], [3] * 3000]),
        )
        self.assertNotEqual(
            result["nonpadding_token_ids_sha256"],
            content_hash([[1, 2], [3] * 3000]),
        )

    def test_incomplete_checkpoint_inventory_is_an_explicit_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            first, missing = (Path(directory) / name for name in ("a.pt", "b.pt"))
            first.write_bytes(b"present")
            report = {"passed": False, "checks": {}, "errors": []}
            with self.assertRaises(VerificationFailure) as raised:
                _require_files(report, "poly_checkpoints", [first, missing])
            self.assertIs(raised.exception.report, report)
            self.assertFalse(report["checks"]["poly_checkpoints"]["passed"])
            self.assertEqual(
                report["checks"]["poly_checkpoints"]["missing"], [str(missing)]
            )
            self.assertIn(str(missing), str(raised.exception))

    @unittest.skipUnless(
        importlib.util.find_spec("safetensors") is not None,
        "requires safetensors",
    )
    def test_safetensors_inventory_counts_header_shapes_and_payload_separately(self):
        header = {
            "a": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
            "b": {"dtype": "F32", "shape": [3, 1], "data_offsets": [24, 36]},
        }
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.safetensors"
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\0" * 36)
            result = safetensors_inventory(path)
            self.assertEqual(result["parameters"], 9)
            self.assertEqual(result["tensor_count"], 2)
            self.assertEqual(result["tensor_payload_bytes"], 36)
            self.assertEqual(result["serialized_bytes"], path.stat().st_size)
            self.assertGreater(result["serialized_bytes"], 36)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "requires torch")
class PopQARouterValidationTests(unittest.TestCase):
    def state(self):
        import torch

        return {
            "layer.common_a": torch.ones(2, 1),
            "layer.common_b": torch.ones(1, 2),
            "layer.residual_a": torch.ones(2, 1),
            "layer.residual_b": torch.ones(1, 2),
            "layer.selector.module_logits": torch.tensor(
                [[0.0, 0.0], [0.0, 0.0], [100.0, -100.0]]
            ),
        }

    def test_fallback_row_does_not_inflate_routing_variation_or_saturation(self):
        result = router_diagnostics(self.state(), ["doc_a", "doc_b"])
        self.assertEqual(result["mean_abs_q"], 0)
        self.assertEqual(result["mean_normalized_entropy"], 1)
        self.assertEqual(result["mean_document_js_nats"], 0)
        self.assertEqual(result["excluded_fallback_rows_per_selector"], 1)
        layer = result["routing_by_layer"]["layer.selector.module_logits"]
        self.assertEqual(layer["known_sigmoid_saturation_count"], 0)
        self.assertEqual(result["nonzero_b_factor_count"], 2)

    def test_nonfinite_adaptation_is_a_clear_failure(self):
        state = self.state()
        state["layer.common_b"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite.*common_b"):
            router_diagnostics(state, ["doc_a", "doc_b"])


if __name__ == "__main__":
    unittest.main()
