# JARVIS – Intelligent Network Intrusion Detection System

> **Project Title:** *A Custom-Trained Network Intrusion Detection Model: A Comparative Evaluation Against Pretrained Large Language Models*

**JARVIS** is our team's independently implemented and trained PyTorch **Feature-Attention Neural Network** for Network Intrusion Detection (NIDS), evaluated comparatively against **Random Forest**, **XGBoost**, **Baseline Standard MLP**, **Experimental 1D-CNN**, and external pretrained LLMs (**Google Gemma** and **Meta Llama 3** via **Ollama**).

*(Gemma and Llama 3 are external pretrained models evaluated strictly for comparison — JARVIS is NOT a wrapper around or renamed copy of any pretrained model.)*

---

## Key Features

- **JARVIS Custom PyTorch Architecture (`FeatureAttentionMLP`)** built from scratch for tabular network flows:
  `Input LayerNorm → Raw Feature Gate → Feature Projection → Residual Feature Attention Module → Configurable FC Blocks (BatchNorm + Activation + Dropout) → Binary Logit`
  - Returns inspectable per-feature attention weights for single-flow explainability.
- **Controlled Baselines & External LLM Benchmarks:**
  - `StandardMLP` (ablation *without* feature attention)
  - `Tabular1DCNN` (optional experimental baseline; no LSTM/BiLSTM on arbitrary tabular column order)
  - `RandomForestIDS` (Scikit-learn)
  - `XGBoostIDS` (XGBoost with class-imbalance `scale_pos_weight`)
  - **Google Gemma** & **Meta Llama 3** (external pretrained LLMs via local Ollama — zero paid APIs, `0/1/3/5`-shot prompting)
- **Anti-Leakage CICIDS2018 Preprocessing:**
  - Multi-CSV loading, encoding fallbacks, embedded header cleanup, missing/infinite/duplicate handling
  - Group-based (day/file), chronological (time-based), or stratified splits
  - All imputers, encoders, scalers, and feature selectors fitted **strictly on the training split**
  - All unknown non-benign attack labels preserved and tracked in metadata
- **Minimal 5-Page SOC Dashboard with 3D Elements:**
  1. **Overview** — 4 floating 3D metric cards, lightweight offline **3D Network Topology Sphere** (decorative, pauses when offscreen/hidden, respects `prefers-reduced-motion`, SVG fallback), traffic distribution chart, recent detection log, live model status
  2. **Dataset & Training** — Section A (Dataset upload/preview/preprocess) + Section B (**Train JARVIS** & baselines with async background training, animated progress, real loss/accuracy curves, optional Optuna tuning)
  3. **Traffic Detection** (**JARVIS Threat Detection**) — Tab 1: Manual Detection (green/red result panel + attention weights) | Tab 2: CSV Batch Detection with CSV download
  4. **Model Comparison** (**JARVIS vs Gemma vs Llama 3**) — clean comparison table (evaluated models only; missing values shown as `—`), F1-score chart, inference-time chart, and local Ollama LLM evaluation expander
  5. **Research Results** — Confusion Matrix, Classification Report, ROC Curve, Experiment History & CSV export

---

## Project Structure

```text
├── app.py                        # Main Streamlit entrypoint (5-page sidebar)
├── config.py                     # Centralized paths, defaults, and JARVIS/model registry
├── requirements.txt
├── .streamlit/config.toml        # Strict SOC dark theme config
├── components/
│   └── network_globe.py          # Isolated offline 3D Canvas network sphere + SVG fallback
├── pages/                        # 5 minimal redesigned SOC pages
│   ├── overview.py
│   ├── dataset_training.py
│   ├── traffic_detection.py
│   ├── model_comparison.py
│   └── research_results.py
├── src/
│   ├── ui_theme.py               # SOC palette, 3D cards, button standardization, Plotly theme
│   ├── ui_cache.py               # Streamlit caching (mtime-invalidated data & model resources)
│   ├── data/                     # Multi-CSV loader, analyzer, anti-leakage preprocessor
│   ├── models/                   # JARVIS (FeatureAttentionMLP), StandardMLP, 1D-CNN, RF, XGB
│   ├── training/                 # Unified trainer, evaluation harness, Optuna tuner
│   ├── llm/                      # Ollama REST client, prompt templates, response parser
│   ├── inference/                # Saved-artifact predictor with timing & attention export
│   └── utils/                    # Metrics, logging, JSON persistence, device helpers
├── data/
│   ├── raw/                      # Place CICIDS2018 CSV files here
│   └── processed/                # Persisted train/val/test splits & LLM pools
├── artifacts/
│   ├── models/                   # Saved .pt / .joblib checkpoints & metadata JSONs
│   ├── preprocessors/            # Saved fitted TabularPreprocessor (.joblib)
│   └── results/                  # Experiment & prediction history logs
└── tests/                        # Pytest unit & integration tests
```

---

## Installation

1. **Create and activate a virtual environment** (Python 3.11+ recommended):
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

---

## Dataset Setup (CICIDS2018)

1. Download the official **CSE-CIC-IDS2018** CSV files from the Canadian Institute for Cybersecurity / AWS Registry of Open Data.
2. Place one or more CSV files inside `data/raw/` **or** upload them directly via **Dataset Management** in the UI.
3. For quick software testing only, the **Dataset Management** page includes a clearly labeled `SYNTHETIC_TEST_ONLY` generator. **Never cite synthetic results as CICIDS2018 research findings.**

---

## Ollama Setup (Gemma & Llama 3 — Free & Local)

1. Install Ollama from https://ollama.com/download
2. Start the server (if not running automatically):
   ```bash
   ollama serve
   ```
3. Pull open-source models:
   ```bash
   ollama pull gemma2:2b
   ollama pull llama3.2:3b
   ```
   *(Optional larger variants if hardware allows: `gemma3:4b`, `gemma2:9b`, `llama3.1:8b`)*
4. Verify availability:
   ```bash
   ollama list
   ```

---

## Running the Application & Tests

**Start the Streamlit dashboard:**
```powershell
streamlit run app.py
```

**Run unit & end-to-end tests:**
```powershell
pytest -v
```

---

## Research Integrity Note

- No metrics, training histories, or dataset counts are fabricated. Empty states are shown when real data or evaluations are absent.
- Tabular ML/DL inputs (scaled numeric vectors) and LLM inputs (structured text prompts) are different representations and are explicitly labeled as such in all comparison tables.
- Ollama/Gemma/Llama 3 evaluations are only logged when a local Ollama server is actually reachable and returns responses.

---

## Remaining 30% Roadmap

- Full-scale CICIDS2018 multi-day training and day-held-out experiments
- Systematic Optuna hyperparameter optimization across all models
- Feature-attention ablation & architecture refinements
- Large-sample 0/1/3/5-shot Gemma vs. Llama 3 comparative experiments
- Statistical significance testing (McNemar / Wilcoxon / multi-seed CIs)
- Unseen-attack (zero-day / leave-one-attack-out) generalization evaluation
- Multiclass attack classification extension & final thesis report/presentation
