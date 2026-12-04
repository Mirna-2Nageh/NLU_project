import unittest

from src.training import (
    build_completion_example,
    pad_completion_batch,
    IGNORE_INDEX,
)

TARGET = {
    "company": "Synthetic Store",
    "date": "2026-01-01",
    "address": "Example Street",
    "total": "25.00",
}


class MockTokenizer:
    def apply_chat_template(
        self, messages, tokenize, add_generation_prompt
    ):
        text = "".join(
            f"{m['role']}:{m['content']}\n"
            for m in messages
        )

        if add_generation_prompt:
            text += "assistant:"

        return text

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class TrainingTests(unittest.TestCase):

    def test_completion_only_labels(self):
        item = build_completion_example(
            MockTokenizer(), "Synthetic receipt",
            TARGET, max_length=2048
        )

        labels = item["labels"]

        boundary = next(
            i for i, label in enumerate(labels)
            if label != IGNORE_INDEX
        )

        self.assertGreater(boundary, 0)

        self.assertTrue(all(
            x == IGNORE_INDEX for x in labels[:boundary]
        ))

        self.assertEqual(
            labels[boundary:],
            item["input_ids"][boundary:]
        )

    def test_sequence_overflow(self):
        with self.assertRaises(ValueError):
            build_completion_example(
                MockTokenizer(), "Synthetic receipt",
                TARGET, max_length=10
            )

    def test_token_boundary_mismatch(self):
        class BrokenTokenizer(MockTokenizer):
            def encode(self, text, add_special_tokens=False):
                ids = super().encode(text)
                if text.endswith("assistant:"):
                    return [999] + ids
                return ids

        with self.assertRaises(ValueError):
            build_completion_example(
                BrokenTokenizer(), "Synthetic receipt",
                TARGET, max_length=2048
            )

    def test_padding_masks(self):
        batch = pad_completion_batch([
            {
                "input_ids": [1, 2, 3],
                "attention_mask": [1, 1, 1],
                "labels": [-100, 2, 3],
            },
            {
                "input_ids": [1, 3],
                "attention_mask": [1, 1],
                "labels": [-100, 3],
            },
        ], pad_token_id=3)

        self.assertEqual(
            batch["labels"][1], [-100, 3, -100]
        )

        self.assertEqual(
            batch["attention_mask"][1], [1, 1, 0]
        )

    def test_no_supervised_tokens(self):
        with self.assertRaises(ValueError):
            pad_completion_batch([{
                "input_ids": [1, 2],
                "attention_mask": [1, 1],
                "labels": [-100, -100],
            }], pad_token_id=0)

    def test_empty_batch(self):
        with self.assertRaises(ValueError):
            pad_completion_batch([], 0)

    def test_missing_pad_token(self):
        with self.assertRaises(ValueError):
            pad_completion_batch([{}], None)

    def test_existing_padding(self):
        batch = pad_completion_batch([{
            "input_ids": [1, 2, 0],
            "attention_mask": [1, 1, 0],
            "labels": [-100, 2, 0],
        }], pad_token_id=0)

        self.assertEqual(
            batch["labels"][0], [-100, 2, -100]
        )


if __name__ == "__main__":
    unittest.main()
