"""Check frozen-route interventions and their retrieval-time interpretation."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TopicRouteInterventionTests(unittest.TestCase):
    def setUp(self):
        import torch
        from projects.poly_encoding import retrieved_poly, topic_probe_run
        from projects.poly_encoding.popqa_common_once import (
            common_once_factors, common_once_merge,
        )

        self.torch = torch
        self.retrieval = retrieved_poly
        self.transform = topic_probe_run.transform_bank
        self.random_map = topic_probe_run.random_donor_map
        self.replay_check = topic_probe_run.native_replay_check
        self.once = common_once_factors
        self.once_context = common_once_merge
        self.docs = ("doc_a", "doc_b", "doc_c")
        generator = torch.Generator().manual_seed(1839)
        layers = {}
        for index in range(84):
            name = f"model.layers.{index // 3}.mlp.{('gate', 'up', 'down')[index % 3]}_proj"
            factors = [torch.randn(shape, dtype=torch.float64, generator=generator)
                       for shape in ((3, 2), (2, 4), (3, 2), (2, 4))]
            q = (-0.75 + index / 1000, 0.125 - index / 2000, 0.625 + index / 4000)
            layers[name] = retrieved_poly.CommonResidualLayerBank(
                common_a=factors[0], common_b=factors[1],
                residual_a=factors[2], residual_b=factors[3],
                q_by_document=dict(zip(self.docs, q)),
                scaling=16.0 if index % 2 else 7.0,
            )
        self.bank = retrieved_poly.CommonResidualBank(self.docs, layers)

    def dense_update(self, layer, docs=None):
        docs = self.docs if docs is None else docs
        factors = [getattr(layer, field) for field in
                   ("common_a", "common_b", "residual_a", "residual_b")]
        a, b = self.once(*factors, [layer.q_by_document[doc] for doc in docs])
        return (a @ b) * layer.scaling

    def assert_shared_factors(self, transformed):
        self.assertEqual(tuple(transformed.document_ids), self.docs)
        self.assertEqual(set(transformed.layers), set(self.bank.layers))
        for name, old in self.bank.layers.items():
            new = transformed.layers[name]
            self.assertEqual(new.scaling, old.scaling)
            for field in ("common_a", "common_b", "residual_a", "residual_b"):
                self.assertIs(getattr(new, field), getattr(old, field))

    def test_native_preserves_snapshot_identity(self):
        self.assertIs(self.transform(self.bank, "native"), self.bank)

    def test_common_only_keeps_one_common_update_with_original_scaling(self):
        torch = self.torch
        changed = self.transform(self.bank, "common_only")
        self.assert_shared_factors(changed)
        for layer in changed.layers.values():
            self.assertEqual(dict(layer.q_by_document), dict.fromkeys(self.docs, 0.0))
            expected = (layer.common_a @ layer.common_b) * layer.scaling
            torch.testing.assert_close(self.dense_update(layer), expected, rtol=1e-12, atol=1e-12)

    def test_bank_mean_keeps_first_moment_and_removes_only_route_variance_term(self):
        torch = self.torch
        changed = self.transform(self.bank, "bank_mean")
        self.assert_shared_factors(changed)
        for name, old in self.bank.layers.items():
            new = changed.layers[name]
            routes = [old.q_by_document[doc] for doc in self.docs]
            mean = sum(routes) / len(routes)
            self.assertTrue(all(abs(new.q_by_document[doc] - mean) < 1e-14 for doc in self.docs))
            self.assertAlmostEqual(sum(new.q_by_document.values()), sum(routes), places=13)
            removed_second_moment = sum(value * value for value in routes) - len(routes) * mean * mean
            expected_removed = removed_second_moment * (old.residual_a @ old.residual_b) * old.scaling
            torch.testing.assert_close(
                self.dense_update(old) - self.dense_update(new),
                expected_removed, rtol=1e-11, atol=1e-11,
            )

    def test_permutation_moves_entire_84_head_vectors_without_mixing_donors(self):
        mapping = {"doc_a": "doc_c", "doc_b": "doc_a", "doc_c": "doc_b"}
        changed = self.transform(self.bank, "permute", mapping)
        self.assert_shared_factors(changed)
        for doc, donor in mapping.items():
            old_vector = [layer.q_by_document[donor] for layer in self.bank.layers.values()]
            new_vector = [layer.q_by_document[doc] for layer in changed.layers.values()]
            self.assertEqual(new_vector, old_vector)

    def test_full_bank_permutation_is_a_structural_null_under_common_once(self):
        torch = self.torch
        mapping = {"doc_a": "doc_b", "doc_b": "doc_c", "doc_c": "doc_a"}
        changed = self.transform(self.bank, "permute", mapping)
        for name, old in self.bank.layers.items():
            new = changed.layers[name]
            q_before = [old.q_by_document[doc] for doc in self.docs]
            q_after = [new.q_by_document[doc] for doc in self.docs]
            self.assertAlmostEqual(sum(q_before), sum(q_after), places=14)
            self.assertAlmostEqual(sum(q * q for q in q_before), sum(q * q for q in q_after), places=14)
            torch.testing.assert_close(self.dense_update(new), self.dense_update(old), rtol=1e-12, atol=1e-12)

    def test_original_routes_and_tensors_are_unchanged_after_all_interventions(self):
        torch = self.torch
        before = {
            name: (dict(layer.q_by_document), {
                field: getattr(layer, field).clone() for field in
                ("common_a", "common_b", "residual_a", "residual_b")
            }) for name, layer in self.bank.layers.items()
        }
        for mode in ("native", "common_only", "bank_mean"):
            self.transform(self.bank, mode)
        self.transform(self.bank, "permute", self.random_map(self.docs, 17))
        for name, layer in self.bank.layers.items():
            routes, factors = before[name]
            self.assertEqual(dict(layer.q_by_document), routes)
            for field, value in factors.items():
                torch.testing.assert_close(getattr(layer, field), value, rtol=0, atol=0)

    def test_random_maps_are_reproducible_bijections_without_fixed_points(self):
        for size in (2, 3, 10):
            docs = tuple(f"d_{i}" for i in range(size))
            for seed in (0, 17, 29, 43):
                with self.subTest(size=size, seed=seed):
                    mapping = self.random_map(docs, seed)
                    self.assertEqual(mapping, self.random_map(docs, seed))
                    self.assertEqual(set(mapping), set(docs))
                    self.assertEqual(set(mapping.values()), set(docs))
                    self.assertTrue(all(doc != donor for doc, donor in mapping.items()))
        with self.assertRaises(ValueError):
            self.random_map(("only_doc",), 17)

    def test_invalid_modes_and_nonbijective_or_unknown_donors_fail(self):
        with self.assertRaises(ValueError):
            self.transform(self.bank, "unknown_mode")
        invalid = [
            None,
            {"doc_a": "doc_b", "doc_b": "doc_c"},
            {"doc_a": "doc_b", "doc_b": "doc_b", "doc_c": "doc_a"},
            {"doc_a": "unknown", "doc_b": "doc_c", "doc_c": "doc_a"},
            {"doc_a": "doc_b", "doc_b": "doc_c", "doc_c": "doc_a", "other": "doc_a"},
        ]
        for mapping in invalid:
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                self.transform(self.bank, "permute", mapping)

    def test_native_replay_compares_serialized_tuple_retrievals_with_reference_lists(self):
        reference = [
            {"test_id": i, "text": f"answer {i}", "retrieval": [["bank_000", f"doc_{i}"]], "f1": 1.0}
            for i in range(2)
        ]
        generated = [
            {**row, "retrieval": [("bank_000", f"doc_{i}")]}
            for i, row in enumerate(reference)
        ]
        # Python container types differ before serialization, as in the native
        # evaluator; JSON gives both sides the same list representation.
        self.assertNotEqual(reference, generated)
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / "reference.json"
            predictions = Path(directory) / "predictions.json"
            baseline.write_text(json.dumps(reference, separators=(",", ":")))
            predictions.write_text(json.dumps(generated, indent=2))
            replay = self.replay_check(baseline, predictions, expected_questions=2)
        self.assertTrue(replay["passed"])
        self.assertEqual(replay["questions"], 2)
        self.assertEqual(replay["differing_test_ids"], [])
        # Replay equality concerns serialized records, rather than whitespace.
        self.assertNotEqual(replay["reference_sha256"], replay["prediction_sha256"])

    def test_native_replay_rejects_changed_text_or_missing_prediction(self):
        reference = [
            {"test_id": i, "text": f"answer {i}", "retrieval": [["bank_000", f"doc_{i}"]]}
            for i in range(2)
        ]
        changed_text = [dict(row) for row in reference]
        changed_text[1]["text"] = "different answer"
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / "reference.json"
            predictions = Path(directory) / "predictions.json"
            baseline.write_text(json.dumps(reference))
            for case, rows in (("changed_text", changed_text), ("missing_row", reference[:1])):
                with self.subTest(case=case):
                    predictions.write_text(json.dumps(rows))
                    replay = self.replay_check(baseline, predictions, expected_questions=2)
                    self.assertFalse(replay["passed"])
                    if case == "changed_text":
                        self.assertEqual(replay["differing_test_ids"], [1])
                    else:
                        self.assertEqual(replay["questions"], 1)

    def test_transformed_snapshot_drives_real_retrieval_context_without_model_mutation(self):
        torch = self.torch
        name = next(iter(self.bank.layers))
        old_layer = self.bank.layers[name]
        single = self.retrieval.CommonResidualBank(self.docs, {name: old_layer})

        class Container(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_name = name
                self.layer = torch.nn.Linear(3, 4, dtype=torch.float64)
                for field in ("common_a", "common_b", "residual_a", "residual_b"):
                    setattr(self, field, torch.nn.Parameter(getattr(old_layer, field).clone()))
                self._enabled = True

            def container_forward(self, inputs):
                return self.layer(inputs)

            def forward(self, inputs):
                return self.container_forward(inputs)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.container = Container()

            def forward(self, inputs):
                return self.container(inputs)

        model = Model().eval()
        torch.manual_seed(48)
        inputs = torch.randn((2, 5, 3), dtype=torch.float64)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        references = [("test_bank", doc) for doc in self.docs]
        with patch.object(self.retrieval, "_common_residual_containers", return_value={name: model.container}):
            for mode in ("native", "common_only", "bank_mean"):
                bank = self.transform(single, mode)
                expected = model.container.layer(inputs) + inputs @ self.dense_update(bank.layers[name])
                with self.once_context(), self.retrieval.retrieved_common_residual(model, {"test_bank": bank}, references):
                    actual = model(inputs)
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                self.assertNotIn("container_forward", model.container.__dict__)
                self.assertNotIn("_retrieved_common_residual_active", model.__dict__)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
