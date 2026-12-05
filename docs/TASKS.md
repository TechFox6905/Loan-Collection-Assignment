# Execution Tasks – Loan Collection Conversation Analysis

**Plan Reference:** [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md)

**Confirmed Technical Choices:**
- **LLM Provider (Approach 3):** Google Gemini (`google-genai`)
- **ML Approach (Approach 2):** Utterance-level TF-IDF + calibrated linear models (with order-aware two-stage features for Task 2)
- **Deployment Target:** Streamlit Community Cloud

---

## Subtask Status Overview

- [x] **Subtask 1:** Project Foundation, Schemas & Data Loader *(Completed)*
- [x] **Subtask 2:** Dataset EDA & Ground-Truth Annotation *(Completed)*
- [x] **Subtask 3:** Approach 1 — Rule-Based (Regex) Detectors *(Completed)*
- [x] **Subtask 4:** Evaluation Framework & Rule-Based Baseline Benchmark *(Completed)*
- [x] **Subtask 5:** Approach 2 — Machine Learning Detectors (TF-IDF + Calibrated Linear Models) *(Completed)*
- [x] **Subtask 6:** Approach 3 — Gemini LLM Detectors *(Completed)*
- [x] **Subtask 7:** Full Comparative Benchmark & Error Analysis *(Completed)*
- [x] **Subtask 8:** Streamlit Application & Community Cloud Packaging *(Completed)*
- [x] **Subtask 9:** Documentation, README & Technical Report (PDF) *(Completed)*

---

## Detailed Task Breakdown

### Subtask 1: Project Foundation, Schemas & Data Loader `[COMPLETED]`
- **Objective:** Set up project dependencies, define typed data/result schemas, and implement a validated conversation JSON loader.
- **Scope:** Configure `pyproject.toml`, create Pydantic models for input utterances and the unified `DetectionResult` contract, and implement JSON loading/validation for the `{speaker, text, stime, etime}` schema.
- **Files:** `pyproject.toml`, `src/call_analyzer/__init__.py`, `src/call_analyzer/schemas.py`, `src/call_analyzer/loader.py`, `tests/test_loader_and_schemas.py`.
- **Acceptance Criteria:**
  - All 100 files in `data/raw/` load cleanly into validated models.
  - Malformed JSONs, missing fields, invalid speakers, or invalid timestamps raise clear validation errors.
- **Verification:** `uv sync` and `uv run pytest tests/test_loader_and_schemas.py -v` (12/12 passed, including all 100 `data/raw/*.json` files).

---

### Subtask 2: Dataset EDA & Ground-Truth Annotation `[COMPLETED]`
- **Objective:** Inspect all 100 calls, codify labeling rules, produce ground-truth annotations for both tasks, and generate leakage-free CV splits.
- **Scope:**
  - Write an EDA and annotation-verification script to inspect turn structures, profanity vocabulary, identity verification phrases, and financial disclosure phrases across all 100 calls.
  - Document unambiguous edge-case rules in `ANNOTATION_GUIDELINES.md`.
  - Label all 100 calls (`labels.json`) with Task 1 speaker-separated labels (`agent_profanity`, `customer_profanity`, utterance indices) and Task 2 compliance labels (`compliance_violation`, verification/disclosure utterance indices).
  - Generate 5-fold stratified CV splits (`splits.json`).
- **Files:** `scripts/eda_and_annotate.py`, `data/annotations/ANNOTATION_GUIDELINES.md`, `data/annotations/labels.json`, `data/annotations/splits.json`.
- **Acceptance Criteria:**
  - 100/100 calls annotated for both tasks with valid utterance indices.
  - Class distributions, edge-case decisions, and CV splits are documented and pass structural validation.
- **Verification:** `uv run python scripts/eda_and_annotate.py --validate` passed (30/100 profanity: 15 Agent, 15 Customer; 20/100 compliance violations; 50/100 clean).

---

### Subtask 3: Approach 1 — Rule-Based (Regex) Detectors `[COMPLETED]`
- **Objective:** Implement a realistic, untuned generic first-pass Rule-Based baseline for Task 1 (Profanity) and Task 2 (Privacy & Compliance Violation).
- **Scope:**
  - `profanity.py`: Utterance-level explicit-profanity regex matching (`explicit_profanity`, `general_vulgarity`) with word-boundary safety and strict Agent vs. Customer attribution.
  - `compliance.py`: Chronological state-machine detector tracking generic identity verification factors before generic financial disclosure patterns.
- **Files:** `src/call_analyzer/rule_based/__init__.py`, `src/call_analyzer/rule_based/profanity.py`, `src/call_analyzer/rule_based/compliance.py`, `tests/test_rule_based.py`.
- **Acceptance Criteria:**
  - Both detectors return valid `DetectionResult` objects with accurate `speakers`, `snippets`, and `latency_ms`.
  - Unit tests cover boundary safety (no substring false positives) and all Task 2 ordering permutations (`verify -> disclose`, `disclose -> verify`, `disclose only`, `verify only`, `neither`).
- **Verification:** `uv run pytest tests/test_rule_based.py -v` (9/9 passed).

---

### Subtask 4: Evaluation Framework & Rule-Based Baseline Benchmark `[COMPLETED]`
- **Objective:** Build the unified evaluation/benchmarking module and establish baseline metrics using the Rule-Based detectors.
- **Scope:**
  - Implement Accuracy, Precision, Recall, F1, confusion matrices, Task 1 speaker-level breakdown, FP/FN call extraction, and latency/cost aggregation.
  - Build CLI benchmark runner (`scripts/run_benchmark.py`).
- **Files:** `src/call_analyzer/evaluation/__init__.py`, `src/call_analyzer/evaluation/metrics.py`, `src/call_analyzer/evaluation/benchmark.py`, `scripts/run_benchmark.py`, `tests/test_evaluation.py`, `reports/results/rule_based_*.json`, `reports/results/summary_metrics.csv`.
- **Acceptance Criteria:**
  - Metric computations match hand-verified synthetic confusion matrices in unit tests.
  - Benchmark runs end-to-end for `rule_based` across all 100 calls and saves structured outputs to `reports/results/`.
- **Verification:** `uv run pytest tests/test_evaluation.py -v` (4/4 passed) and `uv run python scripts/run_benchmark.py --approaches rule_based` (Task 1 F1=0.6364, AvgLat=0.04ms; Task 2 F1=0.4375, AvgLat=0.02ms).

---

### Subtask 5: Approach 2 — Machine Learning Detectors (TF-IDF + Calibrated Linear Models) `[COMPLETED]`
- **Objective:** Build, train, cross-validate, and serialize lightweight supervised ML detectors for both tasks.
- **Scope:**
  - **Task 1:** Utterance-level TF-IDF (word + character n-grams) + calibrated linear classifier (`CalibratedClassifierCV(LogisticRegression)`) evaluated via `splits.json` (grouped by `call_id`) **and** template-grouped CV (`StratifiedGroupKFold` by normalized conversation template) to test generalization to unseen phrasing, aggregated to speaker/call predictions with snippets and probabilities.
  - **Task 2:** Two-stage order-aware pipeline — (1) utterance role classifier (`ID_VERIFY_REQUEST`, `ID_VERIFY_RESPONSE`, `FINANCIAL_DISCLOSURE`, `OTHER`) + (2) chronological sequence-feature classifier predicting financial disclosure before verification.
  - Serialize trained artifacts under `models/` and save out-of-fold CV predictions for fair evaluation.
- **Files:** `src/call_analyzer/ml/__init__.py`, `src/call_analyzer/ml/features.py`, `src/call_analyzer/ml/profanity.py`, `src/call_analyzer/ml/compliance.py`, `scripts/train_ml.py`, `models/*`, `tests/test_ml.py`.
- **Verification:** `uv run python scripts/train_ml.py`, `uv run pytest tests/test_ml.py -v` (4/4 passed), `uv run python scripts/run_benchmark.py --approaches ml` (5-fold OOF: Profanity F1=1.0000, Compliance F1=0.9756; Template-CV: Profanity F1=0.6667, Compliance F1=0.6897).

---

### Subtask 6: Approach 3 — Gemini LLM Detectors `[COMPLETED]`
- **Objective:** Implement Gemini-powered structured-output detectors (`google-genai`) for Task 1 and Task 2.
- **Scope:**
  - Implement Gemini client wrapper (`temperature=0`, retries with `429` delay parsing, token/cost/latency logging, SHA-256 disk cache, `.env` support).
  - Write versioned Task 1 and Task 2 prompts (`prompts.py`) and Pydantic structured-output parsers (`detectors.py`).
- **Files:** `src/call_analyzer/llm/__init__.py`, `src/call_analyzer/llm/client.py`, `src/call_analyzer/llm/prompts.py`, `src/call_analyzer/llm/detectors.py`, `tests/test_llm.py`.
- **Verification:** `uv run pytest tests/test_llm.py -v` (6/6 passed), live `gemini-3.5-flash-lite` benchmark (`--approaches llm --llm-delay 4.3`: Profanity F1=1.0000, Cost/1k=$0.4674; Compliance F1=1.0000, Cost/1k=$0.5062).

---

### Subtask 7: Full Comparative Benchmark & Error Analysis `[COMPLETED]`
- **Objective:** Consolidate all 6 pipelines on the official 100-call dataset and generate comparison tables, charts, and FP/FN error analysis.
- **Files:** `scripts/generate_report_assets.py`, `reports/results/*`, `reports/figures/*`.
- **Verification:** `uv run python scripts/generate_report_assets.py` generated `comparative_analysis.json`, `error_analysis.csv`, and 3 PNG charts (`f1_and_template_cv.png`, `confusion_matrices_raw.png`, `latency_cost_tradeoff.png`).

---

### Subtask 8: Streamlit Application & Community Cloud Packaging `[COMPLETED]`
- **Objective:** Build the interactive Streamlit app and prepare dependencies/config for Streamlit Community Cloud deployment.
- **Files:** `app/streamlit_app.py`, `.streamlit/config.toml`, `requirements.txt`, `tests/test_app_smoke.py`.
- **Verification:** `uv export --no-hashes --no-dev --no-emit-project -o requirements.txt` and `uv run pytest -v` (39/39 passed, including headless `AppTest` smoke tests).

---

### Subtask 9: Documentation, README & Technical Report (PDF) `[COMPLETED]`
- **Objective:** Finalize repository documentation and produce the deliverable Technical Report PDF.
- **Files:** `README.md`, `reports/technical_report.md`, `reports/technical_report.pdf`, `scripts/build_report_pdf.py`, `docs/TASKS.md`.
- **Verification:** Rendered `reports/technical_report.pdf` via headless browser, visually inspected all pages, and verified full `uv run pytest -v` pass.
