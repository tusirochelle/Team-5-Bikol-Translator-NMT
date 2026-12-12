# Phase 4 – Model Evaluation Results

This folder contains the evaluation outputs of the Bato–Caramoran Neural Machine Translation system.

## Evaluation Metrics

The project uses the following evaluation metrics:

- **BLEU** – Measures translation quality based on n-gram overlap.
- **chrF++** – Measures character and word-level similarity.
- **TER** – Measures the number of edits required to match the reference translation.

## Model Comparison

The evaluation compares:

1. Zero-shot NLLB base model.
2. Fine-tuned NLLB with Bato LoRA adapter.
3. Fine-tuned NLLB with Caramoran LoRA adapter.

## Error Analysis

Translation errors are categorized into:

- OOV or untranslated tokens
- Morphological and prefix errors
- Word order and syntax errors

## Output Files

Place generated evaluation reports, comparison tables, and error analysis results in this folder.

*Note: Actual evaluation scores and reports will be added after running the evaluation notebook.*
