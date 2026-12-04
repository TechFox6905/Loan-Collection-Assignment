# Execution Tasks – Loan Collection Conversation Analysis

**Plan Reference:** [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md)

**Confirmed Technical Choices:**
- **LLM Provider (Approach 3):** Google Gemini (`google-genai`)
- **ML Approach (Approach 2):** Utterance-level TF-IDF + calibrated linear models (with order-aware two-stage features for Task 2)
- **Deployment Target:** Streamlit Community Cloud

---

## Subtask Status Overview

- [x] **Subtask 1:** Project Foundation, Schemas & Data Loader *(Completed)*
- [ ] **Subtask 2:** Dataset EDA & Ground-Truth Annotation
- [ ] **Subtask 3:** Approach 1 — Rule-Based (Regex) Detectors
- [ ] **Subtask 4:** Evaluation Framework & Rule-Based Baseline Benchmark
- [ ] **Subtask 5:** Approach 2 — Machine Learning Detectors (TF-IDF + Calibrated Linear Models)
- [ ] **Subtask 6:** Approach 3 — Gemini LLM Detectors
- [ ] **Subtask 7:** Full Comparative Benchmark & Error Analysis
- [ ] **Subtask 8:** Streamlit Application & Community Cloud Packaging
- [ ] **Subtask 9:** Documentation, README & Technical Report (PDF)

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

### Subtask 2: Dataset EDA & Ground-Truth Annotation `[PENDING]`
- **Objective:** Inspect all 100 calls, codify labeling rules, produce ground-truth annotations for both tasks, and generate leakage-free CV splits.
- **Scope:**
  - Write an EDA and annotation-verification script to inspect turn structures, profanity vocabulary, identity verification phrases, and financial disclosure phrases across all 100 calls.
  - Document unambiguous edge-case rules in `ANNOTATION_GUIDELINES.md`.
  - Label all 100 calls (`labels.json`) with Task 1 speaker-separated labels (`agent_profanity`, `customer_profanity`, utterance indices) and Task 2 compliance labels (`compliance_violation`, verification/disclosure utterance indices).
  - Generate 5-fold stratified CV splits (`splits.json`).
- **Expected Files:** `scripts/eda_and_annotate.py`, `data/annotations/ANNOTATION_GUIDELINES.md`, `data/annotations/labels.json`, `data/annotations/splits.json`.
- **Acceptance Criteria:**
  - 100/100 calls annotated for both tasks with valid utterance indices.
  - Class distributions, edge-case decisions, and CV splits are documented and pass structural validation.
- **Verification:** `uv run python scripts/eda_and_annotate.py --validate`.

---

### Subtask 3: Approach 1 — Rule-Based (Regex) Detectors `[PENDING]`
- **Objective:** Implement deterministic Rule-Based detectors for Task 1 (Profanity) and Task 2 (Privacy & Compliance Violation).
- **Scope:**
  - `profanity.py`: Utterance-level multi-tier regex matching with word-boundary safety, obfuscation handling, and strict Agent vs. Customer attribution.
  - `compliance.py`: Chronological state-machine detector tracking identity verification request/completion prior to sensitive financial disclosure.
- **Expected Files:** `src/call_analyzer/rule_based/__init__.py`, `src/call_analyzer/rule_based/profanity.py`, `src/call_analyzer/rule_based/compliance.py`, `tests/test_rule_based.py`.
- **Acceptance Criteria:**
  - Both detectors return valid `DetectionResult` objects with accurate `speakers`, `snippets`, and `latency_ms`.
  - Unit tests cover boundary safety (no substring false positives) and all Task 2 ordering permutations (`verify -> disclose`, `disclose -> verify`, `disclose only`, `verify only`, `neither`).
- **Verification:** `uv run pytest tests/test_rule_based.py -v`.

---

### Subtask 4: Evaluation Framework & Rule-Based Baseline Benchmark `[PENDING]`
- **Objective:** Build the unified evaluation/benchmarking module and establish baseline metrics using the Rule-Based detectors.
- **Scope:**
  - Implement Accuracy, Precision, Recall, F1, confusion matrices, Task 1 speaker-level breakdown, FP/FN call extraction, and latency/cost aggregation.
  - Build CLI benchmark runner (`scripts/run_benchmark.py`).
- **Expected Files:** `src/call_analyzer/evaluation/__init__.py`, `src/call_analyzer/evaluation/metrics.py`, `src/call_analyzer/evaluation/benchmark.py`, `scripts/run_benchmark.py`, `tests/test_evaluation.py`.
- **Acceptance Criteria:**
  - Metric computations match hand-verified synthetic confusion matrices in unit tests.
  - Benchmark runs end-to-end for `rule_based` across all 100 calls and saves structured outputs to `reports/results/`.
- **Verification:** `uv run pytest tests/test_evaluation.py -v` and `uv run python scripts/run_benchmark.py --approaches rule_based`.

---

### Subtask 5: Approach 2 — Machine Learning Detectors (TF-IDF + Calibrated Linear Models) `[PENDING]`
- **Objective:** Build, train, cross-validate, and serialize lightweight supervised ML detectors for both tasks.
- **Scope:**
  - **Task 1:** Utterance-level TF-IDF (word + character n-grams) + calibrated linear classifier (`LogisticRegression` / calibrated `LinearSVC`) evaluated via `StratifiedGroupKFold` grouped by `call_id`, aggregated to speaker/call predictions with snippets and probabilities.
  - **Task 2:** Two-stage order-aware pipeline — (1) utterance role classifier (`ID_VERIFY_REQUEST`, `ID_VERIFY_RESPONSE`, `FINANCIAL_DISCLOSURE`, `OTHER`) + (2) chronological sequence-feature classifier predicting financial disclosure before verification.
  - Serialize trained artifacts under `models/` and save out-of-fold CV predictions for fair evaluation.
- **Expected Files:** `src/call_analyzer/ml/__init__.py`, `src/call_analyzer/ml/features.py`, `src/call_analyzer/ml/profanity.py`, `src/call_analyzer/ml/compliance.py`, `scripts/train_ml.py`, `models/*`, `tests/test_ml.py`.
- **Acceptance Criteria:**
  - Zero call-level leakage across CV folds.
  - Saved models reload cleanly and return calibrated `DetectionResult` outputs with snippets and confidence scores.
- **Verification:** `uv run python scripts/train_ml.py`, `uv run pytest tests/test_ml.py -v`, and `uv run python scripts/run_benchmark.py --approaches ml`.

---

### Subtask 6: Approach 3 — Gemini LLM Detectors `[PENDING]`
- **Objective:** Implement Gemini-powered structured-output detectors (`google-genai`) for Task 1 and Task 2.
- **Scope:**
  - Implement Gemini client wrapper (`temperature=0`, retries, token/cost/latency logging, local response cache).
  - Write versioned Task 1 and Task 2 prompts (`prompts.py`) and Pydantic structured-output parsers (`detectors.py`).
- **Expected Files:** `src/call_analyzer/llm/__init__.py`, `src/call_analyzer/llm/client.py`, `src/call_analyzer/llm/prompts.py`, `src/call_analyzer/llm/detectors.py`, `tests/test_llm.py`.
- **Acceptance Criteria:**
  - Strict JSON schema parsing into `DetectionResult` with speaker attribution, verbatim snippets, rationale, confidence, and token/cost metadata.
  - Local cache prevents duplicate API calls; mocked unit tests pass offline.
- **Verification:** `uv run pytest tests/test_llm.py -v`, live Gemini smoke test on sample calls (with `GEMINI_API_KEY`), and cached full-dataset run (`--approaches llm`).

---

### Subtask 7: Full Comparative Benchmark & Error Analysis `[PENDING]`
- **Objective:** Run all 6 pipelines (2 tasks × 3 approaches) on the identical 100-call dataset and generate comparison tables, charts, and FP/FN error analysis.
- **Scope:**
  - Consolidate metrics (Accuracy, Precision, Recall, F1, FP/FN counts, latency, estimated $/1k calls).
  - Export qualitative FP/FN error-analysis tables and matplotlib figures (confusion matrices, metric comparisons, latency/cost plots).
- **Expected Files:** `scripts/generate_report_assets.py`, `reports/results/*`, `reports/figures/*`.
- **Acceptance Criteria:**
  - Complete reproducible metrics and charts generated for all 3 approaches × 2 tasks.
- **Verification:** Run `scripts/run_benchmark.py --approaches all` and `scripts/generate_report_assets.py`; inspect generated tables and PNG charts.

---

### Subtask 8: Streamlit Application & Community Cloud Packaging `[PENDING]`
- **Objective:** Build the interactive Streamlit app and prepare dependencies/config for Streamlit Community Cloud deployment.
- **Scope:**
  - Build `app/streamlit_app.py` supporting JSON upload (+ sample call selector), Task & Approach selectors, **Present / Not Present** status, **Identified Speaker(s)**, **Supporting Snippets** with timestamps, **Confidence Score**, highlighted transcript, and Gemini API key configuration (`st.secrets` / env / sidebar input).
  - Export pinned `requirements.txt` for Streamlit Community Cloud.
- **Expected Files:** `app/streamlit_app.py`, `.streamlit/config.toml`, `requirements.txt`, `tests/test_app_smoke.py`.
- **Acceptance Criteria:**
  - All 6 Task × Approach combinations work cleanly in the UI; malformed JSONs show friendly validation errors.
  - `requirements.txt` stays synchronized with `pyproject.toml`.
- **Verification:** `uv run pytest`, verify `requirements.txt`, and run `uv run streamlit run app/streamlit_app.py` for end-to-end smoke testing.

---

### Subtask 9: Documentation, README & Technical Report (PDF) `[PENDING]`
- **Objective:** Finalize repository documentation and produce the deliverable Technical Report PDF.
- **Scope:**
  - Write `README.md` with setup, ML training, evaluation reproduction, and Streamlit Cloud deployment instructions.
  - Create `reports/technical_report.md` and export `reports/technical_report.pdf` covering architecture, design decisions, annotation guidelines, experimental results, comparative analysis, production recommendations, limitations, and future improvements.
- **Expected Files:** `README.md`, `reports/technical_report.md`, `reports/technical_report.pdf`, `docs/IMPLEMENTATION_PLAN.md` (if updating confirmed choices).
- **Acceptance Criteria:**
  - `README.md` commands and paths match the actual repo.
  - `reports/technical_report.pdf` includes all required assignment sections and verified experimental numbers/charts.
- **Verification:** Full `uv run pytest` pass, inspect rendered PDF pages, and verify `git status`.
