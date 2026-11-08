# Tanglish Aspect-Based Sentiment Analysis (XLM-R-EGF)

Aspect-based sentiment analysis for code-mixed **Tanglish** (Tamil-English) movie reviews using **XLM-RoBERTa with Emoji-Gated Fusion (`XLMRobertaGatedFusion`)**.

Instead of assigning a single sentiment to an entire review, the model detects and classifies sentiment independently across four movie review aspects:
- **Music** (`bgm`, `paatu`, `anirudh`, `arr`, `yuvan`, ...)
- **Acting** (`nadippu`, `performance`, `hero`, `villain`, ...)
- **Storytelling** (`story`, `screenplay`, `direction`, `climax`, ...)
- **Cinematography** (`camera`, `visuals`, `dop`, `vfx`, `frame`, ...)

Each detected aspect is classified as **Positive**, **Negative**, or **Neutral**, with clause-level routing for mixed-sentiment reviews (e.g., *"Anirudh bgm vera level fire 🔥🔥 ana story romba slow ah pogudhu 😴 acting ok thaan"*).

---

## Architecture & Pipeline

The proposed **`XLMRobertaGatedFusion`** model (`src/models.py`) pairs contextual text representations from `xlm-roberta-base` with a 4-dimensional emoji count vector (`[pos, neg, neu, total]`), projects emojis into the 768-d space, and learns a sigmoid gating vector $g$ to dynamically blend text and emoji features before four parallel aspect classification heads.

| Model Architecture | Inference Pipeline |
| :---: | :---: |
| ![Architecture Overview](proofs/figures/architecture_overview.png) | ![Inference Pipeline](proofs/figures/inference_pipeline.png) |

<details>
<summary>Mathematical Formulation & Threshold Calibration Flow</summary>

| Gated Fusion Formulation | Acting Threshold Calibration |
| :---: | :---: |
| ![Gated Fusion Math](proofs/figures/gated_fusion_math.png) | ![Threshold Calibration](proofs/figures/threshold_calibration.png) |

</details>

---

## Live Inference & Evaluation Proofs

### 1. Live Clause-Based Ensemble Inference (`src/predict.py`)
5-fold ensemble predictions on mixed-sentiment Tanglish reviews with emoji cues:

![CLI Inference Demo](proofs/screenshots/cli_inference_demo.png)

Raw output log: [`proofs/predict_demo_output.txt`](proofs/predict_demo_output.txt)

### 2. 5-Fold Out-of-Fold Error Analysis & Ablation Results (`src/analyze_errors.py`)
Strictly out-of-fold validation across 5 stratified folds (`F1:942, F2:944, F3:944, F4:943, F5:940`):

![OOF Evaluation Summary](proofs/screenshots/oof_evaluation_summary.png)

| Aspect | Support | Macro-F1 (OOF) | Accuracy |
| :--- | :---: | :---: | :---: |
| **Cinematography** | 1,013 | **0.95** | 0.95 |
| **Acting** | 973 | **0.94** | 0.94 |
| **Music** | 1,252 | **0.93** | 0.94 |
| **Storytelling** | 1,475 | **0.80** | 0.80 |

| Per-Aspect Per-Class F1 | 5-Fold CV Macro-F1 |
| :---: | :---: |
| ![Per-Aspect F1](proofs/figures/per_aspect_f1_scores.png) | ![5-Fold Macro-F1](proofs/figures/five_fold_macro_f1.png) |

| Loss Function Ablation | Dataset Class Distribution |
| :---: | :---: |
| ![Ablation Comparison](proofs/figures/ablation_comparison.png) | ![Dataset Distribution](proofs/figures/dataset_distribution.png) |

Full verification artifacts are stored in [`proofs/`](proofs/):
- [`proofs/ablation_summary.csv`](proofs/ablation_summary.csv) & [`proofs/ablation_log_2.0_0.25.txt`](proofs/ablation_log_2.0_0.25.txt)
- [`proofs/error_analysis_all_aspects.txt`](proofs/error_analysis_all_aspects.txt) & [`proofs/error_analysis_gated.csv`](proofs/error_analysis_gated.csv)
- [`proofs/fold_predictions_gated.csv`](proofs/fold_predictions_gated.csv)
- [`proofs/tune_thresholds_raw.txt`](proofs/tune_thresholds_raw.txt)
- [`proofs/storytelling_error_analysis.txt`](proofs/storytelling_error_analysis.txt)

---

## Project Structure

```text
├── data/                       # Annotated, mined, and augmented Tanglish datasets (CSV/TSV)
├── proofs/                     # Verification logs, OOF predictions, ablation outputs, screenshots & figures
│   ├── figures/                # Architecture, pipeline, ablation, and F1 charts
│   └── screenshots/            # Terminal execution screenshots
├── src/
│   ├── data_preprocessing.py   # Text cleaning, emoji extraction, NLI zero-shot annotation, Dataset class
│   ├── models.py               # XLMRobertaBaseline, XLMRobertaConcat, XLMRobertaGatedFusion
│   ├── train.py                # 5-fold group-aware multilabel stratified training + focal loss
│   ├── eval.py                 # Fold evaluation script
│   ├── predict.py              # Clause-based 5-fold ensemble CLI inference
│   ├── download_weights.py     # Fetch trained fold checkpoints from GitHub Release v1.0
│   ├── tune_thresholds.py      # Acting minority-class probability threshold calibration
│   ├── analyze_errors.py       # Out-of-fold confusion matrices & weakness analysis
│   ├── run_ablation.py         # Weighted CE vs Focal Loss ablation runner
│   ├── train_mlm.py            # Domain-adaptive masked language modeling on Tanglish corpus
│   ├── mine_corpus.py          # Corpus mining for underrepresented aspects
│   ├── augment_acting_neutral.py
│   ├── generate_mixed_sentiment.py
│   ├── annotate_with_llm.py    # Groq API annotation pipeline (uses GROQ_API_KEY env var)
│   └── run_local_annotation.py # Local LM Studio annotation pipeline
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Trained Checkpoints (GitHub Release `v1.0`)
Pre-trained 5-fold ensemble weights (`best_gated_fold1..5.pt`) and the domain-adapted `xlm-roberta-tanglish` model are hosted on [GitHub Releases (`v1.0`)](https://github.com/Karthikeyan068/Tanglish-ABSA/releases/tag/v1.0):
```bash
python src/download_weights.py
# Or include the domain-adapted XLM-R backbone:
python src/download_weights.py --include-pretrained
```

### 3. Or Train From Scratch (`XLMRobertaGatedFusion`)
```bash
python src/train.py --model_type gated --epochs 5 --focal_gamma 2.0 --focal_alpha 0.25
```

### 4. Run Loss Ablation & Error Analysis
```bash
python src/run_ablation.py
python src/analyze_errors.py --model gated
python src/tune_thresholds.py
```

### 5. Run Clause-Based Inference
```bash
python src/predict.py --text "Anirudh bgm vera level fire 🔥🔥 ana story romba slow ah pogudhu 😴 acting ok thaan"
```
