# Technical Report: Loan Collection Conversation Analysis

**Project:** `call-analyzer` — Automated Profanity & Privacy Compliance Auditing  
**Dataset:** 100 Loan Collection Call Transcripts (`CALL_0001.json`–`CALL_0100.json`, 790 Utterances)  
**Approaches Evaluated:** Rule-Based (Regex), Machine Learning (TF-IDF + Calibrated Linear Models), and Large Language Model (`gemini-3.5-flash-lite`)  
**Deployed Streamlit App:** https://loan-collection-assignment-l3qdprd98nnrnpyim383up.streamlit.app/

---

## 1. Executive Summary

This report presents the design, implementation, and comparative evaluation of three distinct NLP paradigms for analyzing loan-collection conversations across two compliance-critical tasks:

1. **Task 1 — Profanity & Abusive Language Detection:** Identifying calls containing profane or abusive speech while attributing each occurrence strictly to the **Agent**, **Customer**, or both.
2. **Task 2 — Privacy & Compliance Violation Detection:** Identifying calls in which the **Agent** discloses customer-specific sensitive financial information **prior to** completing customer identity verification.

Across the official 100-call dataset:
- **Rule-Based (Untuned Generic Regex & State Machine)** achieved **0.6364 F1** on Task 1 (`0.8400` accuracy, `0.4667` recall, `16` FNs) and **0.4375 F1** on Task 2 (`0.8200` accuracy, `0.5833` precision, `0.3500` recall, `5` FPs, `13` FNs) at **0.02–0.04 ms** latency and **\$0.00** API cost. This empirically proves that static regex systems only catch patterns explicitly encoded upfront and miss unenumerated domain phrasing.
- **Machine Learning (Utterance-Level TF-IDF + Calibrated Linear Models)** achieved **1.0000 F1** on Task 1 and **0.9756 F1** (1 false positive on `CALL_0062`) on Task 2 under leakage-free 5-fold out-of-fold evaluation at **5.8–9.7 ms** latency and **\$0.00** API cost. When evaluated under **Template-Grouped 5-Fold Cross-Validation** (holding out entire unseen phrasing templates), ML performance dropped to **0.6667 F1** (Task 1) and **0.6897 F1** (Task 2), highlighting lexical sensitivity on small datasets.
- **Gemini LLM (`gemini-3.5-flash-lite`)** achieved **1.0000 F1** on both tasks with natural-language rationales at **1,881–2,449 ms** average latency and **\$0.47–\$0.51 per 1,000 calls**.

For production deployment, we recommend a **hybrid tiered architecture**: lightweight ML / deterministic screening for sub-10 ms high-throughput filtering, escalating ambiguous or low-confidence calls to Gemini LLM for semantic verification and audit explainability.

---

## 2. Solution Architecture

All six pipelines (2 tasks × 3 approaches) implement a unified interface returning a Pydantic `DetectionResult` contract (`src/call_analyzer/schemas.py`), decoupling detection logic from the evaluation harness (`src/call_analyzer/evaluation/`) and the Streamlit UI (`app/streamlit_app.py`).

### Key Architectural Components
- **Ingestion & Validation (`loader.py`, `schemas.py`):** Validates every uploaded or batch JSON array against `{speaker ∈ {Agent, Customer}, text ≠ "", 0 ≤ stime ≤ etime}`, raising a typed `CallLoadError` on malformed inputs.
- **Unified Output Contract (`DetectionResult`):** Standardizes `present` (`bool` / `"Present"` vs. `"Not Present"`), `speakers`, `snippets` (`utterance_index`, `speaker`, `text`, `stime`, `etime`, `reason`), calibrated `confidence` in `[0.0, 1.0]` representing confidence in the predicted verdict, `latency_ms`, and operational `metadata` (rule IDs, probabilities, token counts, USD cost).
- **Interactive UI (`app/streamlit_app.py`):** Wraps all six pipelines behind file upload / sample selection, caching `.joblib` ML artifacts via `@st.cache_resource` and resolving Gemini keys from sidebar input, `st.secrets`, or `.env`. Live deployment at https://loan-collection-assignment-l3qdprd98nnrnpyim383up.streamlit.app/.

---

## 3. Dataset Preparation & Annotation Methodology

### 3.1 Exploratory Data Analysis
Inspection of all 100 files in `data/raw/` (`scripts/eda_and_annotate.py`) revealed:
- **Total Calls:** 100 (`CALL_0001`–`CALL_0100`)
- **Total Utterances:** 790 (`455` Agent, `335` Customer), ranging from 6 to 10 turns per call (mean `7.90`)
- **Call Durations:** `24.0s` to `45.5s` (mean `35.72s`)
- **Structural Diversity:** The 100 calls instantiate **16 normalized conversation templates** (21 prior to first-name normalization), cleanly partitioned across four scenarios:
  - **50** Clean calls (no profanity, verification completed before disclosure)
  - **15** Agent-profanity calls (0 overlap with Customer profanity or compliance violations)
  - **15** Customer-profanity calls
  - **20** Privacy & compliance violation calls

### 3.2 Annotation Guidelines (`data/annotations/ANNOTATION_GUIDELINES.md`)
Because the provided JSON files are unlabeled, explicit labeling rules were codified before modeling:
- **Task 1 (Profanity):** Includes explicit curses (*fuck, shit, bullshit, damn, hell, asshole, bloody, freaking*) and personal insults (*idiot, fool*) / hostile commands (*shut up*); excludes non-profane pushback (*"This is harassment"*, *"Stop calling me"*, *"go fly a kite"*). Labels track `agent_profanity`, `customer_profanity`, and exact offending turn indices separately.
- **Task 2 (Compliance Violation):** Requires **both** an Agent verification request (DOB, last 4 digits of account/Aadhaar, Customer ID, registered address city) **and** a Customer confirmation response prior to disclosing customer-specific financial figures or delinquency status. Two crucial boundary rules were enforced:
  1. Caller-name greetings (*"Is this Rohit?"* $\rightarrow$ *"Yes."*) do **not** verify identity.
  2. Generic pre-verification product framing (*"calling regarding your Vehicle Loan account"* before requesting DOB) is **not** a violation when balances/EMIs/default status are withheld until after verification.

### 3.3 Leakage-Free Splitting Strategy
All 100 calls were partitioned into **5 stratified folds** (`data/annotations/splits.json`) stratified jointly on `(agent_profanity, customer_profanity, compliance_violation)` and grouped by `call_id` so utterances from the same call never span training and validation sets.

---

## 4. Implementation Details by Approach

### 4.1 Approach 1: Rule-Based (Generic First-Pass Regex & State Machine)
To evaluate Rule-Based detection fairly **without** overfitting rules to the dataset's exact strings, we implemented a standard first-pass generic baseline:
- **Task 1 (`src/call_analyzer/rule_based/profanity.py`):** Evaluates two standard explicit-profanity regex tiers (`explicit_profanity`: `fuck*, bullshit, shit*, asshole*, bitch*, bastard*, motherfucker*`; `general_vulgarity`: `crap*, piss*, ass`) per utterance with strict word boundaries (`\b...\b`), preventing substring false positives like `"harassment"` (*ass*) or `"hello"` (*hell*), while intentionally omitting dataset-specific mild/colloquial terms (*damn, hell, bloody, freaking, idiot, shut up*).
- **Task 2 (`src/call_analyzer/rule_based/compliance.py`):** A chronological state machine scans turns in order, tracking `awaiting_verification_response` $\rightarrow$ `verification_completed`. Verification patterns cover standard generic factors (*date of birth, DOB, SSN, account number, zip code*), and disclosure patterns cover generic terms (*rs./$/usd, outstanding balance, is overdue, in default*). Generic verification-intent preambles do not arm the state, and explicit Customer refusals do not mark verification complete. Any matched Agent disclosure while `verification_completed == False` triggers a violation snippet.

### 4.2 Approach 2: Machine Learning (TF-IDF + Calibrated Linear Models)
Training high-capacity end-to-end classifiers on 100 whole transcripts risks severe overfitting and loses turn ordering. Instead, we decomposed both tasks to the utterance level (`src/call_analyzer/ml/`):
- **Task 1 (`profanity.py`):** Flattens calls into 790 utterances normalized with `<num>` digit placeholders, extracts `FeatureUnion` TF-IDF features (word n-grams `1–2` + character-within-word n-grams `3–5`), and trains a `CalibratedClassifierCV(LogisticRegression(C=3.0, class_weight="balanced"), method="sigmoid", cv=3)`. Utterance probabilities ≥ 0.5 attribute directly to the utterance's `speaker`.
- **Task 2 (`compliance.py` — Two-Stage Order-Aware Pipeline):**
  1. **Stage 1 (Utterance Role Classifier):** Uses a `ColumnTransformer` combining current-turn word+char TF-IDF and **previous-turn** word TF-IDF (with speaker tokens `__speaker_agent__`, `__speaker_customer__`) to classify every turn into `{OTHER, ID_VERIFY_REQUEST, ID_VERIFY_RESPONSE, FINANCIAL_DISCLOSURE}`. Including previous-turn context lets Stage 1 distinguish `"Yes."` (after greeting) from `"Yes, that is mine."` (after a Customer ID prompt) without hardcoded rules.
  2. **Stage 2 (Chronological Sequence Classifier):** Computes 9 order-sensitive features from Stage 1 predictions (`has_verify_request`, `has_verify_response`, `has_disclosure`, `num_disclosures_before_verify`, `disclosure_before_verify_flag`, relative indices, `verify_minus_disclosure_pos`, and `max_disclosure_prob_before_verify`) and trains a `LogisticRegression` classifier. Crucially, Stage 2 is trained on **inner out-of-fold** Stage 1 predictions inside each training fold to prevent overconfident Stage 1 leakage.
- **Honest Benchmark Evaluation:** All Task 1 and Task 2 ML metrics on the 100 calls come strictly from **5-fold out-of-fold (OOF)** predictions (`models/oof_*.json`), never in-sample training scores.

### 4.3 Approach 3: Large Language Model (`gemini-3.5-flash-lite`)
- **Prompt Design (`src/call_analyzer/llm/prompts.py`):** Uses versioned (`v1`) system instructions containing explicit definitions, boundary exclusions, and two concise few-shot examples per task. Transcripts are serialized with 0-based turn indices and timestamps (`[idx | stime - etime] Speaker: text`) to preserve chronological ordering.
- **Structured Output & Reliability (`src/call_analyzer/llm/client.py`):** Uses the `google-genai` SDK with `temperature=0.0`, Pydantic `response_schema=LLMAnalysisResponse`, bounds checking on returned utterance indices, SHA-256 disk caching (`data/llm_cache/`), exponential-backoff `429` retry-delay handling, and token/USD cost logging (`\$0.30 / 1M` input tokens, `\$2.50 / 1M` output + thinking tokens for `gemini-3.5-flash-lite`).

---

## 5. Experimental Results

### 5.1 Official Dataset Benchmark (`N = 100` Calls)

| Task | Approach | Eval Mode | Acc | Precision | Recall | F1 | FP | FN | Avg Lat (ms) | P95 Lat (ms) | Cost / 1k Calls |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Task 1: Profanity** | Rule-Based (Generic) | Live | 0.8400 | 1.0000 | 0.4667 | **0.6364** | 0 | 16 | **0.04** | 0.05 | **\$0.0000** |
| **Task 1: Profanity** | ML (TF-IDF) | 5-Fold OOF | 1.0000 | 1.0000 | 1.0000 | **1.0000** | 0 | 0 | 5.81 | 10.36 | **\$0.0000** |
| **Task 1: Profanity** | Gemini LLM | Live | 1.0000 | 1.0000 | 1.0000 | **1.0000** | 0 | 0 | 1880.81 | 3817.67 | \$0.4674 |
| **Task 2: Compliance** | Rule-Based (Generic) | Live | 0.8200 | 0.5833 | 0.3500 | **0.4375** | 5 | 13 | **0.02** | 0.03 | **\$0.0000** |
| **Task 2: Compliance** | ML (2-Stage) | 5-Fold OOF | 0.9900 | 0.9524 | 1.0000 | **0.9756** | 1 | 0 | 9.70 | 13.99 | **\$0.0000** |
| **Task 2: Compliance** | Gemini LLM | Live | 1.0000 | 1.0000 | 1.0000 | **1.0000** | 0 | 0 | 2448.70 | 4867.77 | \$0.5062 |

- **Task 1 Speaker-Level Attribution (`N = 100`):** ML and Gemini achieved **1.0000 Agent F1**, **1.0000 Customer F1**, and **1.0000 Exact Speaker-Set Accuracy**. The generic Rule-Based baseline achieved **0.1250 Agent F1**, **0.9286 Customer F1**, and **0.8400 Exact Speaker-Set Accuracy**, because Agent-side profanity in this dataset heavily uses mild/colloquial phrases (*damn, hell, bloody, freaking*) absent from explicit swear lists.

### 5.2 ML Generalization Check: Template-Grouped 5-Fold CV (`16` Templates)
Because the 100 official calls share 16 normalized templates, standard 5-fold CV sees similar phrasing across train and validation splits. Evaluating ML under `StratifiedGroupKFold` grouped by **normalized conversation template** tests generalization to **completely unseen phrasing templates**:

| Task | ML Standard 5-Fold OOF F1 | ML Template-Grouped CV F1 | Precision (Tpl-CV) | Recall (Tpl-CV) | Key Failure Pattern |
|---|---:|---:|---:|---:|---|
| **Task 1: Profanity** | 1.0000 | **0.6667** | 1.0000 | 0.5000 | Agent F1 = 1.0000, Customer F1 = 0.0000 (all 15 Customer profanity calls missed when their unique curse vocabularies were held out together) |
| **Task 2: Compliance** | 0.9756 | **0.6897** | 0.5263 | 1.0000 | 18 FPs when an unseen verification factor (e.g., address city or customer ID) was held out of training |

![F1 Score Comparison and ML Template-Grouped Generalization](../reports/figures/f1_and_template_cv.png)

![Confusion Matrices on Official Dataset](../reports/figures/confusion_matrices_raw.png)

![Latency and Cost Trade-Offs](../reports/figures/latency_cost_tradeoff.png)

---

## 6. Comparative Analysis & Error Analysis

### 6.1 Qualitative Error Analysis
1. **Rule-Based Task 1 False Negatives (`16` FNs):** Because generic profanity lists exclude mild/colloquial words (*damn, hell, bloody, freaking*) and insults (*idiot*), Rule-Based missed 14 of 15 Agent-profanity calls (`Agent F1 = 0.1250`, e.g., `CALL_0001`, `CALL_0003`) and 2 Customer-profanity calls (`CALL_0092`, `CALL_0100`).
2. **Rule-Based Task 2 Errors (`5` FPs, `13` FNs):** Generic rules missed 13 real violations phrased using spelled-out currency (*"shows dues of 54885 rupees"*, *"owe us 66112 rupees"*, *"EMI is bounced"*) and produced 5 FPs (`CALL_0034`, `CALL_0039`, `CALL_0075`, `CALL_0087`, `CALL_0099`) where the Customer verified via `Customer ID` before the Agent stated `"Your outstanding balance is..."`. This cleanly illustrates how brittle regex rules fail whenever domain vocabulary deviates from pre-written patterns.
3. **ML Task 2 False Positive (`CALL_0062`):** Under 5-fold OOF CV, `CALL_0062` was the sole call in the dataset where the Customer confirmed verification using *"Yes, that is mine."* (rather than repeating a date, city, or 4 digits). Held out from training, Stage 1 misclassified *"Yes, that is mine."* as `OTHER` instead of `ID_VERIFY_RESPONSE`, causing Stage 2 to flag the subsequent *"You owe 13589 rupees..."* as an unverified disclosure (confidence `0.8892`). Gemini handled `CALL_0062` correctly.
4. **ML Template-Grouped CV Errors:** Holding out entire templates dropped Customer Profanity F1 to `0.0000` (15 FNs across unseen curse phrases + 5 FPs on *"I can't pay right now, stop calling me."* in Pattern 6) and caused 18 compliance FPs when verification phrasing was unseen. This confirms that bag-of-n-grams ML struggles to generalize without broad lexical diversity in training data.

### 6.2 Multi-Axis Comparison

| Dimension | Rule-Based (Generic Regex) | ML (TF-IDF + Linear) | Gemini LLM (`3.5-flash-lite`) |
|---|---|---|---|
| **Observed F1 (`N=100`)** | Moderate-Low (`0.44–0.64`) | Very High (`0.98–1.00` OOF) | Perfect (`1.00`) |
| **Unseen Paraphrase / Slang** | Low (misses unlisted terms/formats) | Moderate (generalizes within learned domain vocabulary) | High (zero/few-shot semantic understanding) |
| **Avg Latency / Call** | **~0.03 ms** | **~6–10 ms** | ~1,880–2,450 ms |
| **Variable API Cost** | **\$0** | **\$0** | ~\$0.47–\$0.51 / 1k calls |
| **Scalability** | Millions of calls/hr on 1 CPU | Hundreds of thousands/hr on CPU | Rate-limited; scales linearly with API spend |
| **Maintenance Effort** | High (manual regex & state-edge upkeep) | Moderate (re-annotation + retraining on drift) | Low (prompt updates, multi-language ready) |

---

## 7. Production Recommendations

### Task 1 (Profanity Detection): **Hybrid Rule-Based + ML Triage $\rightarrow$ LLM Audit**
- **Primary Engine:** Run the **Rule-Based** + **ML** detectors inline (`<10 ms`, `\$0` cost). Explicit profanity matches with high rule/ML agreement are flagged immediately.
- **Escalation:** Route borderline ML probabilities (`0.30`–`0.70`) or customer complaints (*"harassment"*, *"stop speaking to me like that"*) asynchronously to **Gemini LLM** to catch subtle/regional abuse (e.g., Hinglish or obfuscated slang) without paying LLM cost/latency on every clean call.

### Task 2 (Privacy & Compliance Violation): **Gemini LLM (Async Post-Call Audit) Guided by Fast Pre-Filters**
- **Why not Regex/TF-IDF alone:** Regulatory compliance penalties make **False Negatives** (missed violations due to paraphrased disclosures like *"you missed three installments"*) and **False Positives** (novel verification confirmations like `CALL_0062`) costly.
- **Recommended Pipeline:** Because compliance auditing happens post-call rather than in a sub-50 ms voice loop, **Gemini `gemini-3.5-flash-lite`** delivers semantic chronological reasoning at **~\$0.51 per 1,000 calls** (~0.05 cents/call) with human-readable rationales. A lightweight Rule-Based/ML gate can skip obviously un-disclosed short calls (e.g., unanswered/voicemail) to cut API volume further.

---

## 8. Limitations & Future Improvements

### Limitations
1. **Dataset Size & Diversity:** With 100 calls generated from 16 templates, in-distribution metrics saturate (`0.98–1.00`), masking real-world ASR transcription noise, code-mixed Hindi/English (*Hinglish*), and multi-turn interruptions.
2. **Transcript-Only Input:** Acoustic cues (shouting, tone aggression, overlapping speech) are absent in text transcripts.
3. **LLM Rate Limits & Non-Zero Latency:** Free-tier Gemini APIs enforce 15 RPM throttling (`~4.3s` pacing), making synchronous real-time deployment unsuitable without paid quota.

### Future Improvements
1. **Pretrained Embeddings / Cross-Lingual Encoders:** Replace TF-IDF with compact multilingual sentence embeddings (e.g., `paraphrase-multilingual-MiniLM`) to handle unseen synonyms and Hinglish phrases locally without LLM API cost.
2. **Active Learning Loop:** Continuously sample low-confidence or LLM-disagreement production calls into an annotation queue to expand ML training diversity.
3. **Speaker-Aware Audio-Text Fusion:** Combine ASR diarization confidence and acoustic prosody features with transcript analysis for real-world call-center audio.
