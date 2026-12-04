import json
import unittest

from src.extraction import (
    parse_output,
    validate_total,
    build_messages,
    format_training_example,
    format_inference_prompt,
)

from src.evaluation import evaluate_predictions


RECORD = {
    "company": "Synthetic Store",
    "date": "2026-01-01",
    "address": "Example Street",
    "total": "25.00",
}


class MockTokenizer:
    def apply_chat_template(
        self, messages, tokenize, add_generation_prompt
    ):
        return {
            "messages": messages,
            "generation_prompt": add_generation_prompt,
        }


class ExtractionTests(unittest.TestCase):

    def test_valid_json(self):
        self.assertEqual(
            parse_output(json.dumps(RECORD)), RECORD
        )

    def test_missing_field(self):
        value = dict(RECORD)
        del value["total"]

        with self.assertRaises(ValueError):
            parse_output(json.dumps(value))

    def test_extra_field(self):
        value = dict(RECORD, extra="invalid")

        with self.assertRaises(ValueError):
            parse_output(json.dumps(value))

    def test_invalid_type(self):
        value = dict(RECORD, total=25)

        with self.assertRaises(ValueError):
            parse_output(json.dumps(value))

    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            parse_output('{"company":"a","company":"b"}')

    def test_non_object(self):
        with self.assertRaises(ValueError):
            parse_output("[]")

    def test_malformed_json(self):
        with self.assertRaises(ValueError):
            parse_output("{invalid")

    def test_markdown_rejected(self):
        with self.assertRaises(ValueError):
            parse_output(
                "```json\n" + json.dumps(RECORD) + "\n```"
            )

    def test_null_fields(self):
        value = dict.fromkeys(RECORD, None)

        self.assertEqual(
            parse_output(json.dumps(value)), value
        )

    def test_valid_total(self):
        for value in ["25.00", "RM 1,250.50", "0", None]:
            self.assertTrue(validate_total(value))

    def test_invalid_total(self):
        for value in ["NaN", "Infinity", "-10", "abc", ""]:
            self.assertFalse(validate_total(value))

    def test_empty_ocr(self):
        with self.assertRaises(ValueError):
            build_messages(" ")

    def test_prompt_consistency(self):
        tokenizer = MockTokenizer()

        train = format_training_example(
            tokenizer, "Synthetic receipt", RECORD
        )

        inference = format_inference_prompt(
            tokenizer, "Synthetic receipt"
        )

        self.assertEqual(
            train["messages"][:-1],
            inference["messages"],
        )

        self.assertFalse(train["generation_prompt"])
        self.assertTrue(inference["generation_prompt"])

    def test_perfect_prediction(self):
        result = evaluate_predictions(
            [json.dumps(RECORD)], [RECORD]
        )

        self.assertEqual(
            result["normalized_exact_match"], 100
        )

    def test_invalid_output_penalty(self):
        result = evaluate_predictions(
            [json.dumps(RECORD), "{}"],
            [RECORD, RECORD],
        )

        self.assertEqual(result["schema_valid_rate"], 50)
        self.assertEqual(result["normalized_exact_match"], 50)
        self.assertEqual(
            result["average_exact_field_accuracy"], 50
        )

    def test_exact_vs_fuzzy(self):
        predicted = dict(RECORD, company="Synthetic Stor")

        result = evaluate_predictions(
            [json.dumps(predicted)], [RECORD]
        )

        self.assertEqual(
            result["normalized_exact_match"], 0
        )

        self.assertEqual(
            result["all_field_fuzzy_match"], 100
        )

    def test_empty_evaluation(self):
        with self.assertRaises(ValueError):
            evaluate_predictions([], [])

    def test_count_mismatch(self):
        with self.assertRaises(ValueError):
            evaluate_predictions(["{}"], [])


if __name__ == "__main__":
    unittest.main()
