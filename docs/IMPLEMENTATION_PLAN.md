# Overall Implementation Plan – Loan Collection Conversation Analysis

## 1. Objective & Scope

Design, implement, evaluate, and deploy a modular NLP system (`call-analyzer`) for analyzing loan-collection call transcripts between **Agents** and **Customers** across **100 call JSON files** (`data/raw/CALL_0001.json`–`CALL_0100.json`).

The assignment requires solving **two tasks** using **three distinct approaches**, comparing them rigorously, and shipping a deployed **Streamlit web application** alongside a **Technical Report (PDF)**:

| Task | Description | Key Challenge |
|---|---|---|
| **Task 1: Profanity Detection** | Identify calls with profane or abusive language, strictly distinguishing **Agent-side** vs. **Customer-side** usage. | Speaker attribution, obfuscated/colloquial profanity, and avoiding false positives on harmless words or emotional frustration without abuse. |
| **Task 2: Privacy & Compliance Violation Detection** | Identify calls where the **Agent** shares sensitive financial information **before** verifying the customer's identity. | Temporal/sequential ordering (*disclosure prior to verification*), distinguishing generic product mentions from customer-specific sensitive financial disclosure, and verifying confirmation vs. request. |

For **both tasks**, we will build and compare:
1. **Rule-Based (Regex / Pattern State Machine)**
2. **Machine Learning (Supervised NLP)**
3. **Large Language Model (LLM with Structured Prompting)**

---

## 2. Target Project Architecture

```text
Loan-Collection-Assignment/
├── AGENTS.md
├── pyproject.toml                  # uv project config & dependencies (source of truth)
├── requirements.txt                # Pinned export for Streamlit Cloud / pip compatibility
├── README.md                       # Setup, training, evaluation, and deployment guide
├── data/
│   ├── raw/                        # 100 original call JSON files (read-only)
│   └── annotations/
│       ├── ANNOTATION_GUIDELINES.md
│       ├── labels.json             # Ground-truth labels + supporting utterance indices
│       └── splits.json             # Reproducible CV folds / train-test split
├── docs/
│   ├── AI_ML_Engineer_Assignment_Loan_Collection (2).md
│   └── IMPLEMENTATION_PLAN.md
├── models/                         # Serialized ML models & vectorizers (or download/train script)
├── reports/
│   ├── figures/                    # Confusion matrices, metric comparison & latency charts
│   ├── results/                    # Raw evaluation JSON/CSV outputs per approach & task
│   └── technical_report.pdf        # Final deliverable PDF
├── scripts/
│   ├── eda_and_annotate.py         # Dataset inspection & annotation validation helper
│   ├── train_ml.py                 # Train & serialize ML models with CV evaluation
│   ├── run_benchmark.py            # Run all 6 pipelines & export comparative metrics
│   ├── generate_report_assets.py   # Export comparative tables & figures
│   └── build_report_pdf.py         # Render technical_report.pdf
├── src/
│   └── call_analyzer/
│       ├── __init__.py
│       ├── schemas.py              # Pydantic models for transcripts & unified detection outputs
│       ├── loader.py               # JSON loading & schema validation
│       ├── rule_based/
│       │   ├── profanity.py        # Task 1 regex + boundary/speaker attribution
│       │   └── compliance.py       # Task 2 sequential state machine (verify -> disclose)
│       ├── ml/
│       │   ├── features.py         # Utterance-level & order-aware sequence feature builders
│       │   ├── profanity.py        # Task 1 ML trainer & predictor
│       │   └── compliance.py       # Task 2 ML trainer & predictor
│       ├── llm/
│       │   ├── client.py           # Provider wrapper, retries, caching, latency/token tracking
│       │   ├── prompts.py          # Versioned prompts & few-shot examples
│       │   └── detectors.py        # Task 1 & Task 2 LLM detectors with schema parsing
│       └── evaluation/
│           ├── metrics.py          # Accuracy, P/R/F1, confusion matrix, FP/FN extraction
│           └── benchmark.py        # Unified runner across dataset & cost/latency profiling
├── app/
│   └── streamlit_app.py            # Interactive Streamlit UI for Task 1 & Task 2 across all 3 approaches
└── tests/
    ├── test_app_smoke.py
    ├── test_evaluation.py
    ├── test_llm.py
    ├── test_loader_and_schemas.py
    ├── test_ml.py
    └── test_rule_based.py
```

### Unified Output Contract
Every detector (Rule-Based, ML, LLM) for both tasks will return a consistent `DetectionResult` schema:
- `call_id`: `str`
- `task`: `"profanity"` | `"compliance"`
- `approach`: `"rule_based"` | `"ml"` | `"llm"`
- `present`: `bool` (`Present` / `Not Present`)
- `speakers`: `list[Literal["Agent", "Customer"]]` (for Task 1: speakers who used profanity; for Task 2: `["Agent"]` when violated, `[]` otherwise)
- `snippets`: `list[EvidenceSnippet]` (exact utterance index, `speaker`, `text`, `stime`, `etime`, and brief reason/matched span)
- `confidence`: `float | None` (`0.0`–`1.0` where applicable)
- `latency_ms`: `float`
- `metadata`: `dict` (e.g., token usage, estimated cost, matched rule IDs)

---

## 3. Dataset Preparation & Ground-Truth Annotation

Because the dataset contains **100 unlabeled call transcripts**, rigorous evaluation requires clean, consistent ground truth before modeling:
1. **Exploratory Data Analysis (EDA):**
   - Scan all 100 JSON files for schema validity, utterance counts, speaker turn patterns, profanity vocabulary, verification types, and financial disclosure phrasing.
2. **Written Annotation Guidelines (`data/annotations/ANNOTATION_GUIDELINES.md`):**
   - **Task 1 rules:** Define what counts as profane/abusive language vs. mere rudeness/frustration (e.g., *"shut up"* / *"damn"* / *"idiot"* vs. *"stop calling me"*), and record **separate binary labels** for `agent_profanity` and `customer_profanity` (plus overall `profanity_present`) and supporting utterance indices.
   - **Task 2 rules:** Define exact boundaries for:
     - *Identity Verification*: DOB, address, customer ID, last-4/full account number, Aadhaar/PAN/SSN, etc. Note whether verification must be both requested by Agent and confirmed by Customer before disclosure.
     - *Sensitive Financial Information*: Customer-specific balance, loan amount, EMI amount, due/overdue/bounced status, payment details. Explicitly adjudicate edge cases (e.g., an Agent saying *"calling regarding your Vehicle Loan account"* prior to verification vs. stating specific EMI/dues prior to verification).
3. **Splitting Strategy:**
   - Use **5-Fold Stratified Cross-Validation** (stratified on the target label) for ML evaluation across all 100 calls so every call gets an out-of-fold prediction without data leakage, enabling an apples-to-apples comparison against Rule-Based and LLM on the exact same 100 calls.

---

## 4. Technical Design of the Three Approaches

### Approach 1: Rule-Based (Generic First-Pass Regex & Pattern State Machine)
- **Task 1 (Profanity):**
  - Generic explicit-profanity regex tiers (`explicit_profanity`, `general_vulgarity`) with strict word boundaries (`\b`) to avoid false positives, evaluated **per utterance** for deterministic `Agent` vs. `Customer` attribution without dataset-overfit mild slang rules.
- **Task 2 (Compliance Violation):**
  - Sequential state machine iterating through utterances in chronological order (`stime` / list index):
    - Track state: `verification_requested` $\rightarrow$ `verification_completed` (Customer responds without explicit refusal).
    - Check each `Agent` utterance against generic sensitive financial disclosure patterns (`rs./$/usd`, `outstanding balance`, `is overdue`, `in default`).
    - Trigger violation if sensitive financial info is disclosed while `verification_completed` is `False` (handling both *never verified* and *disclosed before verification*).

### Approach 2: Machine Learning
With $N = 100$ calls, end-to-end training of deep models on full transcripts risks severe overfitting. Instead, we decompose each task into a sample-rich representation:
- **Task 1 (Profanity) — Utterance-Level Classifier:**
  - Train on individual utterances ($\sim 700\text{–}1{,}000$ utterances across 100 calls, grouped by `call_id` during CV via `StratifiedGroupKFold` so utterances from the same call never leak across train/val!).
  - Features: TF-IDF (word n-grams 1–2 + character n-grams 3–5 to capture morphological/obfuscated variants).
  - Model candidates compared during CV: **Logistic Regression** (calibrated probabilities), **LinearSVC + CalibratedClassifierCV**, and optionally pretrained **sentence/transformer embeddings + Logistic Regression** for comparison.
  - Aggregation: Any utterance predicted positive maps directly to its `speaker` (`Agent` / `Customer`), gives exact snippets, and yields call-level probability via $\max$ utterance probability per speaker/call.
- **Task 2 (Compliance Violation) — Order-Aware Two-Stage Pipeline:**
  - A bag-of-words over an entire call cannot tell whether verification happened *before* or *after* disclosure.
  - **Stage 1 (Utterance Role Classifier):** Supervised ML classifier trained (grouped by `call_id`) to classify each utterance into semantic roles: `ID_VERIFY_REQUEST`, `ID_VERIFY_RESPONSE`, `FINANCIAL_DISCLOSURE`, `OTHER`.
  - **Stage 2 (Sequence Feature / Temporal Classifier):** Compute structural sequence features from Stage 1 predictions (`first_disclosure_idx`, `first_verify_completed_idx`, `disclosure_before_verify`, count of pre-verification disclosures, etc.) and predict call-level compliance violation with calibrated confidence and exact offending utterance snippets.

### Approach 3: Large Language Model (LLM)
- **Design:**
  - Single-call structured JSON prompt per task (zero-shot baseline + refined few-shot prompt referencing explicit Task 1 / Task 2 definitions).
  - Full transcript serialized with numbered turns, speaker tags, and timestamps (`[idx | stime-etime] Speaker: text`) so the LLM accurately tracks temporal order and speaker attribution.
  - Strict structured output schema (verdict, speakers, utterance indices, rationale, confidence) parsed and validated with Pydantic, with deterministic decoding (`temperature=0`).
- **Engineering & Documentation:**
  - Cache responses locally by `(call_id, task, prompt_version, model)` during evaluation to avoid redundant API charges and enable deterministic re-scoring.
  - Log prompt/completion tokens, API latency, estimated cost per 100 and per 1,000 calls, failure modes, and prompt iteration notes.

---

## 5. Comparative Evaluation Framework

All 6 pipelines (2 tasks × 3 approaches) will be evaluated on the exact same 100-call ground truth:

- **Task 1 Metrics:**
  - Call-level: Accuracy, Precision, Recall, F1
  - Speaker-attributed: Agent-side P/R/F1, Customer-side P/R/F1, and exact speaker-set match accuracy
- **Task 2 Metrics:**
  - Call-level: Accuracy, Precision, Recall, F1, Confusion Matrix (FP/FN counts)
- **Operational Metrics:**
  - Average & P95 latency per call (`ms`)
  - Estimated cost per 1,000 calls (`$`)
  - Scalability, cold-start/infra footprint, and maintenance complexity (adding a new compliance rule or language)
- **Qualitative Error Analysis:**
  - Side-by-side inspection of False Positives and False Negatives across all 3 approaches.
- **Production Recommendation:**
  - Concrete, evidence-backed recommendation per task (e.g., hybrid/cascaded rule + ML + LLM triage for cost/latency vs. recall).

---

## 6. Streamlit Application Design

`app/streamlit_app.py` will satisfy all assignment UI requirements and remain intuitive for evaluators:
- **Inputs:**
  - File uploader accepting any `.json` matching the `{speaker, text, stime, etime}` array schema (with friendly validation error messages on malformed inputs)
  - Optional quick-load selector for sample dataset calls to aid demoing
  - **Detection Task** selector: `Profanity Detection` | `Privacy & Compliance Violation`
  - **Detection Approach** selector: `Rule-Based (Regex)` | `Machine Learning` | `LLM`
  - Optional sidebar API key override for the LLM approach (falls back to environment variable / Streamlit Secrets)
- **Outputs:**
  - Clear **Detection Result** badge: **Present** / **Not Present**
  - **Identified Speaker(s)**: **Agent** / **Customer** (where applicable; for Task 1 explicitly showing Agent, Customer, or Both)
  - **Confidence Score** (percentage/progress bar, or clearly labeled `N/A (Deterministic Rule)` / heuristic score)
  - **Supporting Conversation Snippet(s)** with speaker badge, `[stime - etime]` timestamps, and reason
  - Expandable **Full Transcript Viewer** with offending utterances highlighted, plus execution latency

---

## 7. Testing & Verification Strategy

- **Unit & Integration Tests (`pytest`):**
  - `loader.py` & `schemas.py`: Valid calls, empty calls, missing keys, invalid speaker values, non-numeric timestamps.
  - `rule_based`: Word-boundary safety (no substring false positives), speaker separation, and all Task 2 ordering permutations (`verify -> disclose`, `disclose -> verify`, `disclose only`, `verify only`, `neither`).
  - `ml`: Leakage-free CV grouping check (`call_id` never spans train & test folds), model save/load round-trip, inference output shape & schema conformance.
  - `llm`: Mocked API responses testing JSON parsing, retry handling, and malformed output recovery.
  - `evaluation`: Metric math verification against known toy confusion matrices.
- **End-to-End Verification:**
  - Run full benchmark script and verify reproducible outputs in `reports/results/`.
  - Launch and smoke-test the Streamlit app across all 6 Task × Approach combinations with valid and invalid JSON inputs.

---

## 8. Deliverables Plan

1. **GitHub Repository:** Modular source code, Streamlit app, serialized ML models (or deterministic training command), `pyproject.toml` + `requirements.txt`, tests, and comprehensive `README.md`.
2. **Technical Report (PDF):** Generated from structured markdown/LaTeX or HTML-to-PDF pipeline containing architecture diagrams, design decisions, annotation guidelines, experimental tables & charts, error analysis, production recommendations, limitations, and future work.
3. **Deployed Streamlit Application:** Live public URL (e.g., Streamlit Community Cloud) verified end-to-end.

---

## 9. Risks, Trade-Offs & Decisions to Confirm

### Key Risks & Mitigations
- **Small dataset ($N=100$):** Mitigated via utterance-level decomposition + `StratifiedGroupKFold` CV (preventing call leakage) rather than overfitting high-capacity models on 100 whole documents.
- **Ambiguity in Task 2 edge cases:** Mitigated by inspecting all 100 calls upfront and codifying clear, defensible rules in `ANNOTATION_GUIDELINES.md`.
- **LLM API availability in deployed Streamlit UI:** Mitigated by supporting Streamlit Secrets, environment variables, and an optional UI sidebar API key input.

### Evaluation Rigor on Template-Structured Data
- Keep `data/raw/` (`100` calls) completely unmodified as the official source-of-truth benchmark.
- Because the `100` calls come from `16` normalized templates, evaluating Approach 1 with generic untuned rules exposes regex brittleness on unenumerated domain phrasing, while evaluating Approach 2 under both `splits.json` (stratified 5-fold OOF CV) and **Template-Grouped 5-Fold CV** (`StratifiedGroupKFold` grouped by normalized conversation template) measures ML generalization to unseen phrasing templates without altering `data/raw/`.

### Confirmed Technical Decisions
1. **LLM Provider:** **Google Gemini** (`google-genai`).
2. **ML Scope:** **Utterance-level TF-IDF + calibrated linear models** (with an order-aware two-stage pipeline for Task 2).
3. **Deployment Target:** **Streamlit Community Cloud**.
