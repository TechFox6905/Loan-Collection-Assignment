"""Two-stage order-aware TF-IDF + calibrated linear compliance detector (Task 2)."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from call_analyzer.ml.features import build_role_vectorizer, normalize_utterance_text
from call_analyzer.schemas import Conversation, DetectionResult, EvidenceSnippet

ROLE_OTHER = "OTHER"
ROLE_VERIFY_REQUEST = "ID_VERIFY_REQUEST"
ROLE_VERIFY_RESPONSE = "ID_VERIFY_RESPONSE"
ROLE_FINANCIAL_DISCLOSURE = "FINANCIAL_DISCLOSURE"
ROLE_CLASSES = (
    ROLE_OTHER,
    ROLE_VERIFY_REQUEST,
    ROLE_VERIFY_RESPONSE,
    ROLE_FINANCIAL_DISCLOSURE,
)

DEFAULT_COMPLIANCE_MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "models" / "compliance_model.joblib"
)


def build_role_pipeline(random_state: int = 42) -> Pipeline:
    """Stage 1: Utterance-level context-aware role classifier."""
    base_clf = LogisticRegression(
        C=4.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )
    calibrated_clf = CalibratedClassifierCV(
        estimator=base_clf,
        method="sigmoid",
        cv=3,
    )
    return Pipeline(
        steps=[
            ("features", build_role_vectorizer()),
            ("classifier", calibrated_clf),
        ]
    )


def build_sequence_classifier(random_state: int = 42) -> LogisticRegression:
    """Stage 2: Chronological order-aware classifier predicting violation."""
    return LogisticRegression(
        C=2.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )


def build_utterance_role_frame(conversation: Conversation) -> pd.DataFrame:
    """Create a DataFrame with speaker-tagged current and previous utterance texts."""
    rows: list[dict[str, str]] = []
    for idx, utt in enumerate(conversation.utterances):
        curr_text = f"__speaker_{utt.speaker.lower()}__ {normalize_utterance_text(utt.text)}"
        if idx == 0:
            prev_text = "__start_of_call__"
        else:
            prev = conversation.utterances[idx - 1]
            prev_text = f"__speaker_{prev.speaker.lower()}__ {normalize_utterance_text(prev.text)}"
        rows.append({"curr_input": curr_text, "prev_input": prev_text})
    return pd.DataFrame(rows)


def extract_role_dataset(
    conversations: list[Conversation],
    labels_by_id: dict[str, dict],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build utterance-role DataFrame, string role targets, and grouping call_ids."""
    frames: list[pd.DataFrame] = []
    targets: list[str] = []
    groups: list[str] = []

    for conv in conversations:
        row = labels_by_id[conv.call_id]
        req_set = set(row["verification_request_indices"])
        resp_set = set(row["verification_response_indices"])
        disc_set = set(row["disclosure_indices"])

        frames.append(build_utterance_role_frame(conv))
        for idx in range(len(conv.utterances)):
            if idx in req_set:
                targets.append(ROLE_VERIFY_REQUEST)
            elif idx in resp_set:
                targets.append(ROLE_VERIFY_RESPONSE)
            elif idx in disc_set:
                targets.append(ROLE_FINANCIAL_DISCLOSURE)
            else:
                targets.append(ROLE_OTHER)
            groups.append(conv.call_id)

    return pd.concat(frames, ignore_index=True), targets, groups


def compute_sequence_features(
    conversation: Conversation,
    role_probs: np.ndarray,
    role_classes: list[str],
) -> tuple[np.ndarray, dict]:
    """Derive chronological order features from Stage 1 utterance role predictions."""
    class_to_col = {name: i for i, name in enumerate(role_classes)}
    disc_col = class_to_col[ROLE_FINANCIAL_DISCLOSURE]
    resp_col = class_to_col[ROLE_VERIFY_RESPONSE]
    req_col = class_to_col[ROLE_VERIFY_REQUEST]

    n = len(conversation.utterances)
    pred_roles: list[str] = []
    for idx, utt in enumerate(conversation.utterances):
        row_probs = role_probs[idx].copy()
        # Enforce physical speaker feasibility: Agents don't give customer verification responses,
        # and Customers don't make Agent verification requests or disclosures.
        if utt.speaker == "Agent":
            row_probs[resp_col] = 0.0
        else:
            row_probs[req_col] = 0.0
            row_probs[disc_col] = 0.0
        pred_roles.append(role_classes[int(np.argmax(row_probs))])

    req_indices = [i for i, r in enumerate(pred_roles) if r == ROLE_VERIFY_REQUEST]
    resp_indices = [i for i, r in enumerate(pred_roles) if r == ROLE_VERIFY_RESPONSE]
    disc_indices = [i for i, r in enumerate(pred_roles) if r == ROLE_FINANCIAL_DISCLOSURE]

    first_resp_idx = resp_indices[0] if resp_indices else n
    disclosures_before_verify = [i for i in disc_indices if i < first_resp_idx]

    pre_verify_disc_probs = [
        float(role_probs[i, disc_col])
        for i in range(first_resp_idx)
        if conversation.utterances[i].speaker == "Agent"
    ]
    max_disc_prob_before_verify = max(pre_verify_disc_probs) if pre_verify_disc_probs else 0.0

    min_disc_rel = (disc_indices[0] / n) if disc_indices else 1.0
    min_resp_rel = (resp_indices[0] / n) if resp_indices else 1.0
    verify_minus_disc = min_resp_rel - min_disc_rel if disc_indices else -1.0

    features = np.array(
        [
            float(len(req_indices) > 0),
            float(len(resp_indices) > 0),
            float(len(disc_indices) > 0),
            float(len(disclosures_before_verify)),
            float(len(disclosures_before_verify) > 0),
            float(min_disc_rel),
            float(min_resp_rel),
            float(verify_minus_disc),
            float(max_disc_prob_before_verify),
        ],
        dtype=float,
    )

    details = {
        "pred_roles": pred_roles,
        "req_indices": req_indices,
        "resp_indices": resp_indices,
        "disc_indices": disc_indices,
        "disclosures_before_verify": disclosures_before_verify,
        "max_disc_prob_before_verify": round(max_disc_prob_before_verify, 4),
    }
    return features, details


class MLComplianceDetector:
    """Two-stage ML detector predicting sensitive financial disclosure before verification."""

    def __init__(
        self,
        role_pipeline: Pipeline | None = None,
        sequence_classifier: LogisticRegression | None = None,
        model_path: str | Path = DEFAULT_COMPLIANCE_MODEL_PATH,
        threshold: float = 0.5,
    ) -> None:
        self.threshold = threshold
        if role_pipeline is not None and sequence_classifier is not None:
            self.role_pipeline = role_pipeline
            self.sequence_classifier = sequence_classifier
        else:
            path = Path(model_path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Trained ML compliance model not found at '{path}'. "
                    "Run `uv run python scripts/train_ml.py` first."
                )
            bundle = joblib.load(path)
            self.role_pipeline = bundle["role_pipeline"]
            self.sequence_classifier = bundle["sequence_classifier"]
            self.threshold = float(bundle.get("threshold", threshold))

    def detect(self, conversation: Conversation) -> DetectionResult:
        """Classify utterance roles first, then classify chronological sequence features."""
        start = time.perf_counter()

        frame = build_utterance_role_frame(conversation)
        role_probs = np.asarray(self.role_pipeline.predict_proba(frame))
        role_classes = list(self.role_pipeline.classes_)

        seq_vec, details = compute_sequence_features(conversation, role_probs, role_classes)
        viol_prob = float(self.sequence_classifier.predict_proba(seq_vec.reshape(1, -1))[0, 1])
        present = viol_prob >= self.threshold

        snippets: list[EvidenceSnippet] = []
        if present:
            evidence_indices = details["disclosures_before_verify"]
            if not evidence_indices:
                # Fall back to the highest-probability Agent disclosure turn before verification.
                first_resp = details["resp_indices"][0] if details["resp_indices"] else len(conversation.utterances)
                disc_col = role_classes.index(ROLE_FINANCIAL_DISCLOSURE)
                agent_turns = [
                    (i, float(role_probs[i, disc_col]))
                    for i in range(first_resp)
                    if conversation.utterances[i].speaker == "Agent"
                ]
                if agent_turns:
                    best_idx = max(agent_turns, key=lambda x: x[1])[0]
                    evidence_indices = [best_idx]

            for idx in evidence_indices:
                utt = conversation.utterances[idx]
                snippets.append(
                    EvidenceSnippet(
                        utterance_index=idx,
                        speaker=utt.speaker,
                        text=utt.text,
                        stime=utt.stime,
                        etime=utt.etime,
                        reason=f"ML compliance violation probability: {viol_prob:.2%} (pre-verification disclosure)",
                    )
                )

        confidence = round(viol_prob if present else (1.0 - viol_prob), 4)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 4)

        return DetectionResult(
            call_id=conversation.call_id,
            task="compliance",
            approach="ml",
            present=present,
            speakers=["Agent"] if present else [],
            snippets=snippets,
            confidence=min(1.0, max(0.0, confidence)),
            latency_ms=latency_ms,
            metadata={
                "threshold": self.threshold,
                "violation_prob": round(viol_prob, 4),
                "verification_request_indices": details["req_indices"],
                "verification_response_indices": details["resp_indices"],
                "disclosure_indices": details["disc_indices"],
            },
        )
