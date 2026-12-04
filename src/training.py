"""Training utilities for completion-only supervised fine-tuning."""

from src.extraction import (
    format_training_example,
    format_inference_prompt,
)

IGNORE_INDEX = -100


def build_completion_example(
    tokenizer, ocr_text, target, max_length=512
):
    if max_length < 2:
        raise ValueError("Invalid sequence limit")

    prompt = format_inference_prompt(tokenizer, ocr_text)

    full_text = format_training_example(
        tokenizer, ocr_text, target
    )

    prompt_ids = tokenizer.encode(
        prompt, add_special_tokens=False
    )

    full_ids = tokenizer.encode(
        full_text, add_special_tokens=False
    )

    boundary = len(prompt_ids)

    if not prompt_ids:
        raise ValueError("Empty prompt")

    if full_ids[:boundary] != prompt_ids:
        raise ValueError(
            "Training and inference token boundaries differ"
        )

    if len(full_ids) <= boundary:
        raise ValueError("No assistant completion tokens")

    if len(full_ids) > max_length:
        raise ValueError(
            "Sequence exceeds limit; refusing silent truncation"
        )

    labels = (
        [IGNORE_INDEX] * boundary
        + full_ids[boundary:]
    )

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def pad_completion_batch(features, pad_token_id):
    if not features:
        raise ValueError("Empty batch")

    if pad_token_id is None:
        raise ValueError("Tokenizer requires a padding token")

    max_length = max(
        len(item["input_ids"]) for item in features
    )

    batch = {
        "input_ids": [],
        "attention_mask": [],
        "labels": [],
    }

    for item in features:
        ids = list(item["input_ids"])
        mask = list(item["attention_mask"])
        labels = list(item["labels"])

        if not ids or not (
            len(ids) == len(mask) == len(labels)
        ):
            raise ValueError("Invalid training feature")

        if any(value not in (0, 1) for value in mask):
            raise ValueError("Invalid attention mask")

        labels = [
            label if active else IGNORE_INDEX
            for label, active in zip(labels, mask)
        ]

        if not any(
            label != IGNORE_INDEX for label in labels[1:]
        ):
            raise ValueError("No supervised completion tokens")

        padding = max_length - len(ids)

        batch["input_ids"].append(
            ids + [pad_token_id] * padding
        )

        batch["attention_mask"].append(
            mask + [0] * padding
        )

        batch["labels"].append(
            labels + [IGNORE_INDEX] * padding
        )

    return batch


class CompletionOnlyCollator:
    def __init__(self, tokenizer):
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features):
        import torch

        batch = pad_completion_batch(
            features, self.pad_token_id
        )

        return {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in batch.items()
        }


def select_precision():
    import torch

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()

    return {
        "bf16": bool(bf16),
        "fp16": bool(cuda and not bf16),
    }
