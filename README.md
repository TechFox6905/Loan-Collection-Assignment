# Call Analyzer – Loan Collection Conversation Analysis

**Live Streamlit App:** https://loan-collection-assignment-l3qdprd98nnrnpyim383up.streamlit.app/

Automated NLP analysis pipeline and interactive Streamlit application for auditing loan-collection transcripts across two compliance tasks and three distinct detection paradigms:

1. **Task 1 — Profanity & Abusive Language Detection:** Flags profane or abusive utterances and attributes them strictly to **Agent**, **Customer**, or both.
2. **Task 2 — Privacy & Compliance Violation Detection:** Detects whether the **Agent** discloses customer-specific sensitive financial information **before** completing customer identity verification.

Each task is implemented and benchmarked across **three approaches**:
- **Rule-Based (Regex & Chronological State Machine)**
- **Machine Learning (Utterance-Level TF-IDF + Calibrated Linear Models; Two-Stage Order-Aware Pipeline for Task 2)**
- **Large Language Model (Google Gemini `gemini-3.5-flash-lite` with Pydantic Structured Output)**

---

## Repository Structure

```text
Loan-Collection-Assignment/
├── .streamlit/config.toml            # Streamlit theme & headless server config
├── app/
│   └── streamlit_app.py              # Interactive Streamlit UI
├── data/
│   ├── raw/                          # 100 official call JSON files (CALL_0001..CALL_0100)
│   └── annotations/
│       ├── ANNOTATION_GUIDELINES.md  # Ground-truth labeling rules & edge-case criteria
│       ├── labels.json               # Call-level + utterance-index annotations
│       └── splits.json               # 5-fold stratified CV split manifest
├── docs/
│   ├── IMPLEMENTATION_PLAN.md
│   └── TASKS.md
├── models/                           # Serialized ML models (.joblib) & 5-fold OOF predictions
├── reports/
│   ├── figures/                      # Generated evaluation & trade-off charts
│   ├── results/                      # Benchmark JSON/CSV outputs & error analysis
│   ├── technical_report.md           # Technical report source
│   └── technical_report.pdf          # Deliverable technical report PDF
├── scripts/
│   ├── eda_and_annotate.py           # Dataset EDA & annotation validator
│   ├── train_ml.py                   # Train & CV-evaluate ML models (5-fold + template-CV)
│   ├── run_benchmark.py              # Run evaluation across approaches & tasks
│   ├── generate_report_assets.py     # Export comparative tables & figures
│   └── build_report_pdf.py           # Render technical_report.pdf
├── src/call_analyzer/
│   ├── schemas.py                    # Pydantic models & unified DetectionResult contract
│   ├── loader.py                     # JSON ingestion & schema validation
│   ├── rule_based/                   # Task 1 regex & Task 2 state machine
│   ├── ml/                           # TF-IDF feature builders & calibrated linear detectors
│   ├── llm/                          # Gemini client, prompts, disk cache & detectors
│   └── evaluation/                   # Classification, speaker, and operational metrics
├── tests/                            # Pytest suite (39 tests)
├── pyproject.toml                    # uv project config (source of truth)
└── requirements.txt                  # Pinned dependencies for Streamlit Community Cloud
```

---

## Setup & Installation

### Option A: Using `uv` (Recommended for Local Development)
```bash
uv sync
```

### Option B: Using `pip`
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Gemini API Key Configuration (Required only for the LLM approach)
Create a `.env` file in the repository root (ignored by git) or export `GEMINI_API_KEY`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

---

## Reproducing EDA, Training, Evaluation & Tests

```bash
# 1. Validate dataset annotations and 5-fold CV splits
uv run python scripts/eda_and_annotate.py --validate

# 2. Train ML models (outputs models/*.joblib, OOF predictions, and template-CV metrics)
uv run python scripts/train_ml.py

# 3. Run benchmarks (add --llm-delay 4.3 for Gemini 15 RPM Free Tier pacing)
uv run python scripts/run_benchmark.py --approaches rule_based
uv run python scripts/run_benchmark.py --approaches ml
uv run python scripts/run_benchmark.py --approaches llm --llm-delay 4.3

# 4. Generate comparative tables and charts
uv run python scripts/generate_report_assets.py

# 5. Run unit & Streamlit smoke tests
uv run pytest -v
```

---

## Benchmark Summary (Official Dataset, N=100 Calls)

| Task | Approach | Accuracy | Precision | Recall | F1 | Avg Latency | Est. Cost / 1k Calls |
|---|---|---:|---:|---:|---:|---:|---:|
| **Profanity** | Rule-Based (Generic Regex) | 0.8400 | 1.0000 | 0.4667 | **0.6364** | 0.04 ms | \$0.0000 |
| **Profanity** | ML (5-Fold OOF) | 1.0000 | 1.0000 | 1.0000 | **1.0000** | 5.81 ms | \$0.0000 |
| **Profanity** | ML (Template-Grouped CV) | 0.8500 | 1.0000 | 0.5000 | **0.6667** | 5.47 ms | \$0.0000 |
| **Profanity** | Gemini (`gemini-3.5-flash-lite`) | 1.0000 | 1.0000 | 1.0000 | **1.0000** | 1880.81 ms | \$0.4674 |
| **Compliance** | Rule-Based (Generic Regex) | 0.8200 | 0.5833 | 0.3500 | **0.4375** | 0.02 ms | \$0.0000 |
| **Compliance** | ML (5-Fold OOF) | 0.9900 | 0.9524 | 1.0000 | **0.9756** | 9.70 ms | \$0.0000 |
| **Compliance** | ML (Template-Grouped CV) | 0.8200 | 0.5263 | 1.0000 | **0.6897** | 9.22 ms | \$0.0000 |
| **Compliance** | Gemini (`gemini-3.5-flash-lite`) | 1.0000 | 1.0000 | 1.0000 | **1.0000** | 2448.70 ms | \$0.5062 |

- **Rule-Based Generalization Note:** An untuned first-pass generic regex baseline only detects explicitly listed patterns (`Agent F1 = 0.1250`, `Customer F1 = 0.9286` on Profanity; `5` FP + `13` FN on Compliance), demonstrating why ML and LLM approaches outperform static rules on unseen domain phrasing.
- **ML Template-Grouped 5-Fold CV:** Holds out entire normalized conversation templates across folds (`16` unique templates) to measure ML generalization to completely unseen phrasing (details in [technical_report.pdf](./reports/technical_report.pdf)).

---

## Running & Deploying the Streamlit App

- **Live Deployed App:** https://loan-collection-assignment-l3qdprd98nnrnpyim383up.streamlit.app/

### Run Locally
```bash
uv run streamlit run app/streamlit_app.py
```

### Deploy on Streamlit Community Cloud
1. Push this repository to GitHub (ensure `models/*.joblib` and `requirements.txt` are committed).
2. In **Streamlit Community Cloud**, create a new app pointing to:
   - **Main file path:** `app/streamlit_app.py`
   - **Python version:** `3.11`
3. Under **App Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   ```
   *(Users can also supply a temporary API key directly in the app sidebar.)*
