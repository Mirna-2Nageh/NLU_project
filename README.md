# LLM Fine-Tuning for Intelligent Document Processing

**Parameter-Efficient Fine-Tuning | Structured Information Extraction | LLM Evaluation**

An applied AI research project investigating parameter-efficient
fine-tuning of large language models for structured information
extraction from receipt OCR text.

The project adapts Qwen2.5-7B-Instruct using 4-bit QLoRA to transform
unstructured document text into machine-readable JSON records.

## Engineering Objectives

- Adapt a general-purpose LLM to a domain-specific extraction task.
- Reduce training resource requirements using quantization and LoRA.
- Compare zero-shot and fine-tuned extraction performance.
- Enforce structured output contracts.
- Separate exact matching from approximate matching.
- Improve training reliability through completion-only supervision.
- Support downstream document processing and business automation.

## System Architecture

```mermaid
flowchart TD
    A[Receipt OCR Text] --> B[Data Cleaning]
    B --> C[Instruction Formatting]
    C --> D[Qwen2.5-7B-Instruct]
    E[4-bit NF4 Quantization] --> D
    F[Trainable LoRA Adapters] --> D
    D --> G[Structured JSON Generation]
    G --> H[Output Validation]
    H --> I[Extraction Evaluation]
    H --> J[Downstream Business Systems]
```

The project consumes OCR text rather than performing image-based
OCR itself. Downstream business integration is a potential
application, not an implemented production integration.

## Dataset

The original experiment used the SROIE 2019 receipt dataset.

| Split | Samples |
|---|---:|
| Training | 564 |
| Validation | 62 |
| Available test set | 347 |
| Total | 973 |
| Evaluated test subset | 50 |

The extraction task targets four fields:

- Company name
- Transaction date
- Company address
- Total amount

Dataset reference:
[SROIE dataset on Kaggle](https://www.kaggle.com/datasets/urbikn/sroie-datasetv2)

Dataset files are not distributed with this repository.

## Fine-Tuning Configuration

| Parameter | Configuration |
|---|---|
| Base model | Qwen2.5-7B-Instruct |
| Method | QLoRA |
| Quantization | 4-bit NF4 |
| Double quantization | Enabled |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Learning rate | 2e-4 |
| Epochs | 3 |
| Per-device batch size | 1 |
| Gradient accumulation | 16 |
| Configured sequence length | 512 |
| Optimizer | Paged AdamW 8-bit |
| Scheduler | Cosine |
| Training GPU | NVIDIA Tesla T4 |
| GPU memory | 15.6 GB |

LoRA adapters were applied to attention and feed-forward
projection layers while the base model remained frozen.

## Parameter-Efficient Adaptation

LoRA represents the weight update through low-rank matrices:

$$W' = W_0 + \frac{\alpha}{r}BA$$

The original experiment recorded:

| Measurement | Recorded value |
|---|---:|
| Trainable adapter parameters | 40,370,176 |
| Optimizer steps | 108 |
| Training loss | 0.0491 |
| Training runtime | 21,968 seconds |
| Exported adapter directory | 173 MB |

The original notebook reported approximately 0.92% trainable
parameters relative to its quantized tensor parameter count.
That denominator is not the nominal parameter count of
the original unquantized model.

## Historical Evaluation Results

The original Kaggle experiment compared the zero-shot base model
with the fine-tuned model on the same 50-sample test subset.

| Metric | Baseline | Fine-tuned | Change |
|---|---:|---:|---:|
| JSON parse rate | 100.00% | 100.00% | 0.00 pp |
| All-field fuzzy match | 48.00% | 84.00% | +36.00 pp |
| Average fuzzy field accuracy | 81.00% | 96.00% | +15.00 pp |
| ROUGE-L | 91.65% | 95.98% | +4.33 pp |
| Normalized edit similarity | 91.41% | 98.33% | +6.92 pp |

### Per-Field Results

| Field | Baseline | Fine-tuned | Change |
|---|---:|---:|---:|
| Company | 74% | 98% | +24 pp |
| Date | 84% | 100% | +16 pp |
| Address | 76% | 92% | +16 pp |
| Total | 90% | 94% | +4 pp |

These are historical results preserved from the original
notebook and project presentation, not independently reproduced
measurements.

The original metric named exact match actually used fuzzy
field matching with a similarity threshold of 0.85.
JSON parsing did not enforce the strict schema now implemented
in the refactored utilities.

Training and inference prompt templates also differed in the
original source. These limitations affect interpretation of
the historical comparison.

Aggregate evidence:
[Historical metrics](results/historical_metrics.json).

## Structured Extraction Contract

The refactored extraction module requires exactly four fields.

Example synthetic output:

```json
{
  "company": "Synthetic Store",
  "date": "2026-01-01",
  "address": "Example Street",
  "total": "25.00"
}
```

This example illustrates the output contract. It is not a
newly generated prediction from the trained adapter.

The validation layer supports:

- Required field enforcement.
- Unexpected field rejection.
- Duplicate JSON key rejection.
- String or null field types.
- Malformed output rejection.
- Separate numeric total validation.

## Training Reliability

The refactored training utilities introduce a shared prompt
construction interface for training and inference.

```mermaid
flowchart TD
    A[OCR Text and Target JSON] --> B[Shared Message Builder]
    B --> C[Tokenizer Chat Template]
    C --> D[Prompt and Full Sequence Tokenization]
    D --> E[Token Boundary Validation]
    E --> F[Completion-Only Labels]
    F --> G[Attention Mask and Padding]
    G --> H[Trainer-Ready Batch]
```

Engineering improvements include:

- Shared training and inference message construction.
- Token boundary consistency checks.
- Prompt label masking with ignore index -100.
- Attention-mask-based padding exclusion.
- Rejection of empty supervised completions.
- Explicit sequence overflow rejection.
- Hardware-aware floating-point precision selection.

These utilities are intended for a future corrected training
run. They have not been integrated into a completed GPU
fine-tuning run.

## Evaluation Engineering

The standalone evaluation module distinguishes:

- Strict schema validity.
- Normalized exact record matching.
- All-field fuzzy matching.
- Exact field-level accuracy.
- Fuzzy field-level accuracy.
- Numeric total contract validity.

Invalid predictions remain in the evaluation denominator.

The corrected fuzzy metric uses Python SequenceMatcher.
It is not identical to the historical Levenshtein-based
metric and must not be compared directly without qualification.

## Repository Structure

```text
NLU_project/
├── README.md
├── requirements.txt
├── requirements-training.txt
├── src/
│   ├── __init__.py
│   ├── extraction.py
│   ├── evaluation.py
│   └── training.py
├── tests/
│   ├── test_extraction.py
│   └── test_training.py
├── results/
│   └── historical_metrics.json
└── some-problems (2).ipynb
```

The notebook preserves the historical research implementation.
Saved execution outputs have been removed from the current
repository snapshot.

## Technology Stack

| Layer | Technologies |
|---|---|
| Foundation model | Qwen2.5 |
| Deep learning | PyTorch |
| LLM framework | Hugging Face Transformers |
| Fine-tuning | PEFT, LoRA, QLoRA, TRL |
| Quantization | bitsandbytes |
| Data processing | Hugging Face Datasets |
| Evaluation | Python, Levenshtein, ROUGE-L |
| Automated testing | unittest |

## Getting Started

The core extraction and evaluation modules can be tested
without downloading model weights or installing GPU libraries.

```bash
git clone https://github.com/Mirna-2Nageh/NLU_project.git
cd NLU_project

python3 -m unittest discover -s tests -v
```

### Validate a Structured Record

```python
from src.extraction import parse_output

record = parse_output(
    '{"company":"Synthetic Store",'
    '"date":"2026-01-01",'
    '"address":"Example Street",'
    '"total":"25.00"}'
)

print(record)
```

### GPU Research Environment

The original notebook requires access to a compatible GPU
environment, the SROIE dataset and the base model.

The candidate training dependency list is provided in
`requirements-training.txt`. It is not a verified lockfile.

The original trained adapter is not currently available
in this repository. Model inference requires recovering
the original adapter or performing a new training run.

## Automated Validation

The refactored utilities passed 26 automated unit tests.

Coverage includes:

- JSON and schema validation.
- Duplicate key rejection.
- Exact and fuzzy evaluation.
- Invalid prediction penalties.
- Prompt construction consistency.
- Completion-only label masking.
- Token boundary mismatch rejection.
- Sequence overflow handling.
- Padding exclusion.

The tests use synthetic data and mock tokenizers.
They do not establish real-model extraction accuracy.

## Limitations

- Historical evaluation covers only 50 test samples.
- Original adapter weights are currently unavailable.
- Historical metrics have not been independently reproduced.
- Corrected training utilities have not been used for retraining.
- Real Qwen tokenizer compatibility remains to be validated.
- Full GPU dependency compatibility is unverified.
- No production deployment or end-to-end OCR integration is claimed.

## References

- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT](https://github.com/huggingface/peft)
- [Hugging Face TRL](https://github.com/huggingface/trl)

## Author

**Mirna Nageh — AI Software Engineer**

- [Professional Portfolio](https://mirna-2nageh.github.io/MY_Portofolio/)
- [GitHub](https://github.com/Mirna-2Nageh)
- [LinkedIn](https://www.linkedin.com/in/mirna-nageh-botros/)

This repository documents applied AI research and engineering.
Third-party models and datasets remain subject to their
respective licenses and usage terms.
