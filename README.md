# Team 5 – Bikol Translator NMT

## Low-Resource Bato–Caramoran Neural Machine Translation System

### Project Overview

This project develops a low-resource Neural Machine Translation (NMT) system for English-to-Bato and English-to-Caramoran translation using the NLLB-200-distilled-600M multilingual model and Parameter-Efficient Fine-Tuning (PEFT) with LoRA.

The project aims to support translation research and provide a web-based interface where users can enter English sentences and receive translations in Bato or Caramoran.

### Project Objectives

- Develop an English-to-Bato translation system.
- Develop an English-to-Caramoran translation system.
- Prepare and clean aligned parallel-language datasets.
- Fine-tune a multilingual pretrained model using LoRA.
- Develop a web-based translation application.
- Evaluate translation performance using standard NMT metrics.

### Project Phases

#### Phase 1 – Corpus Preparation and Data Preprocessing

- Parallel corpus preparation.
- Text cleaning and Unicode normalization.
- Removal of duplicate and incomplete sentence pairs.
- Train, validation, and test splitting (70/15/15).
- Data leakage checking.
- Vocabulary and sentence-length analysis.

#### Phase 2 – Model Fine-Tuning and PEFT Optimization

- Base model: NLLB-200-distilled-600M.
- Parameter-efficient fine-tuning using LoRA.
- LoRA target modules: q_proj and v_proj.
- AdamW optimizer.
- Learning-rate warmup and linear decay.
- Training and validation loss monitoring.
- Separate Bato and Caramoran adapters.

#### Phase 3 – Middleware API and Web Translation Interface

- FastAPI backend.
- HTML, CSS, and JavaScript frontend.
- English source text input.
- Bato and Caramoran target dialect selection.
- Translation API: POST /api/v1/translate.
- User feedback API: POST /api/v1/feedback.
- SQLite feedback database.
- Inference latency and experimental confidence estimate.
- Public access through ngrok.

#### Phase 4 – Model Evaluation and Error Analysis

- Zero-shot versus fine-tuned model comparison.
- BLEU evaluation.
- chrF++ evaluation.
- TER evaluation.
- Identification of untranslated or OOV tokens.
- Morphological and prefix error analysis.
- Word-order and syntax error analysis.

### Technologies Used

- Python
- Google Colab
- PyTorch
- Hugging Face Transformers
- NLLB-200-distilled-600M
- PEFT and LoRA
- FastAPI
- HTML, CSS, and JavaScript
- SQLite
- ngrok
- SacreBLEU

### Repository Structure

```text
Team-5-Bikol-Translator-NMT/
│
├── notebooks/
│   └── Flood_Control_Tusi_Chavez.ipynb
│
├── backend/
│   ├── main.py
│   └── requirements.txt
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── data/
│
├── docs/
│
├── models/
│
├── results/
│
├── .gitignore
└── README.md
```

### Dataset Information

The project uses an aligned parallel dataset with three columns:

- English
- Bato
- Caramoran

The dataset is cleaned, normalized, deduplicated, and divided into training, validation, and testing subsets.

### Model Information and Research Limitations

The project uses NLLB-200-distilled-600M as its pretrained multilingual base model.

The current experimental configuration uses:

- Source language code: `eng_Latn`
- Target-language proxy: `tgl_Latn`

NLLB does not provide dedicated native language codes for Bato and Caramoran. Therefore, the Tagalog target-language code is an experimental proxy, not native support for these dialects. Translation quality must be evaluated using the project's test dataset.

The project uses separate LoRA adapters for Bato and Caramoran.

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| BLEU | Measures n-gram translation overlap |
| chrF++ | Measures character and word-level similarity |
| TER | Measures translation edit rate |

### Running the Project

The project notebook is designed for Google Colab.

1. Open the notebook in Google Colab.
2. Select an available GPU runtime.
3. Upload the Excel dataset.
4. Run the preprocessing and dataset splitting phase.
5. Train the Bato and Caramoran LoRA adapters.
6. Launch the FastAPI backend.
7. Connect through ngrok.
8. Open the generated website URL.
9. Evaluate the trained models using the test dataset.

### Project Status

Research and development.

Actual translation performance and evaluation results should be added after completing the experiments.

### Team

Team 5 – Bikol Translator NMT

### GitHub Repository:
https://github.com/tusirochelle/Team-5-Bikol-Translator-NMT

Model Adapter Release:

https://github.com/tusirochelle/Team-5-Bikol-Translator-NMT/releases/tag/v1.0.0


