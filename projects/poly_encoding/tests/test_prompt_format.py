"""Keep instruction-model QA training and generation on the same chat format."""

import unittest

from projects.poly_encoding.case_study import generation_prompt, tokenize_training
from projects.poly_encoding.data import qa_prompt, training_rows


class FakeTokenizer:
    chat_template = "test template"
    eos_token_id = 99

    def __init__(self):
        self.calls = []

    def __call__(self, text, **kwargs):
        self.calls.append(("plain", text, kwargs))
        return {"input_ids": [1, 2, 3]}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.calls.append(("chat", messages, add_generation_prompt))
        if tokenize:
            return [11, 12, 13]
        return "".join(
            f"<{message['role']}>{message['content']}<end>" for message in messages
        ) + ("<assistant>" if add_generation_prompt else "")


class PromptFormatTests(unittest.TestCase):
    def document(self):
        return {
            "id": "doc",
            "text": "Aster is in Cedar Bay.",
            "rewrite": "Cedar Bay hosts Aster.",
            "train_qa": [
                {"question": f"Where is Aster {n}?", "answer": "Cedar Bay"}
                for n in range(3)
            ],
        }

    def test_chat_training_preserves_full_user_assistant_sequence_and_template_ending(
        self,
    ):
        document = self.document()
        tokenizer = FakeTokenizer()
        rows = training_rows([document])
        encoded = tokenize_training(tokenizer, rows, 128, "chat")
        self.assertEqual(encoded[0]["input_ids"], [1, 2, 3, 99])
        self.assertEqual(encoded[1]["input_ids"], [11, 12, 13])
        kind, messages, add_prompt = tokenizer.calls[1]
        self.assertEqual(kind, "chat")
        self.assertFalse(add_prompt)
        self.assertEqual(messages[-1], {"role": "assistant", "content": "Cedar Bay"})
        self.assertIn(document["text"], messages[0]["content"])
        self.assertFalse(messages[0]["content"].endswith("Answer:"))

    def test_chat_generation_begins_assistant_turn_and_omits_article_without_context(
        self,
    ):
        tokenizer = FakeTokenizer()
        prompt = generation_prompt(tokenizer, "Where is Aster?")
        self.assertTrue(prompt.endswith("<assistant>"))
        self.assertNotIn("Article:", prompt)
        self.assertNotIn("Answer:", prompt)
        context_prompt = generation_prompt(
            tokenizer, "Where is Aster?", "Aster is in Cedar Bay."
        )
        self.assertIn("Aster is in Cedar Bay.", context_prompt)

    def test_plain_mode_remains_available_and_missing_chat_template_fails(self):
        tokenizer = FakeTokenizer()
        self.assertEqual(
            generation_prompt(tokenizer, "Q?", prompt_format="plain"), qa_prompt("Q?")
        )
        tokenizer.chat_template = None
        with self.assertRaises(ValueError):
            generation_prompt(tokenizer, "Q?")
        with self.assertRaises(ValueError):
            tokenize_training(tokenizer, training_rows([self.document()]), 128, "chat")


if __name__ == "__main__":
    unittest.main()
