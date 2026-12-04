"""Strict and fuzzy structured extraction evaluation."""

from difflib import SequenceMatcher

from src.extraction import (
    FIELDS,
    parse_output,
    validate_record,
    validate_total,
)


def normalize(value):
    if value is None:
        return None

    return " ".join(value.casefold().split())


def exact_field_match(predicted, expected):
    return normalize(predicted) == normalize(expected)


def field_similarity(predicted, expected):
    a = normalize(predicted)
    b = normalize(expected)

    if a is None or b is None:
        return float(a is None and b is None)

    return SequenceMatcher(
        None, a, b, autojunk=False
    ).ratio()


def evaluate_predictions(predictions, references, threshold=0.85):
    if len(predictions) != len(references):
        raise ValueError("Prediction/reference count mismatch")

    if not predictions:
        raise ValueError("Evaluation dataset is empty")

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid fuzzy threshold")

    n = len(predictions)

    valid_count = 0
    exact_count = 0
    fuzzy_count = 0
    total_valid_count = 0

    exact_fields = dict.fromkeys(FIELDS, 0)
    fuzzy_fields = dict.fromkeys(FIELDS, 0)

    for raw, reference in zip(predictions, references):
        reference = validate_record(reference)

        try:
            prediction = parse_output(raw)
        except (ValueError, TypeError, AttributeError):
            # Invalid outputs remain in the denominator.
            continue

        valid_count += 1

        exact = {}
        fuzzy = {}

        for field in FIELDS:
            exact[field] = exact_field_match(
                prediction[field], reference[field]
            )

            fuzzy[field] = field_similarity(
                prediction[field], reference[field]
            ) >= threshold

            exact_fields[field] += int(exact[field])
            fuzzy_fields[field] += int(fuzzy[field])

        exact_count += int(all(exact.values()))
        fuzzy_count += int(all(fuzzy.values()))

        total_valid_count += int(
            validate_total(prediction["total"])
        )

    return {
        "samples": n,
        "schema_valid_rate": 100 * valid_count / n,
        "normalized_exact_match": 100 * exact_count / n,
        "all_field_fuzzy_match": 100 * fuzzy_count / n,
        "average_exact_field_accuracy":
            100 * sum(exact_fields.values()) / (n * len(FIELDS)),
        "average_fuzzy_field_accuracy":
            100 * sum(fuzzy_fields.values()) / (n * len(FIELDS)),
        "valid_total_contract_rate": 100 * total_valid_count / n,
        "per_field_exact_accuracy": {
            k: 100 * v / n for k, v in exact_fields.items()
        },
        "per_field_fuzzy_accuracy": {
            k: 100 * v / n for k, v in fuzzy_fields.items()
        },
    }
