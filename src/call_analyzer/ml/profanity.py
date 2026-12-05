"""Utterance-level TF-IDF + calibrated linear profanity detector (Task 1)."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from call_analyzer.ml.features import build_profanity_vectorizer, normalize_utterance_text
from call_analyzer.schemas import Conversation, DetectionResult, EvidenceSnippet, Speaker

DEFAULT_PROFANITY_MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "models" / "profanity_model.joblib"
)


def build_profanity_pipeline(random_state: int = 42) -> Pipeline:
    """Construct an utterance-level TF-IDF + calibrated LogisticRegression pipeline."""
    base_clf = LogisticRegression(
        C=3.0,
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
            ("features", build_profanity_vectorizer()),
            ("classifier", calibrated_clf),
        ]
    )


def extract_profanity_utterance_dataset(
    conversations: list[Conversation],
    labels_by_id: dict[str, dict],
) -> tuple[list[str], list[int], list[str]]:
    """Flatten conversations into utterance texts, binary labels, and grouping call_ids."""
    texts: list[str] = []
    targets: list[int] = []
    groups: list[str] = []

    for conv in conversations:
        row = labels_by_id[conv.call_id]
        profane_indices = set(row["agent_profanity_indices"]) | set(row["customer_profanity_indices"])
        for idx, utt in enumerate(conv.utterances):
            texts.append(normalize_utterance_text(utt.text))
            targets.append(1 if idx in profane_indices else 0)
            groups.append(conv.call_id)

    return texts, targets, groups


class MLProfanityDetector:
    """Predict Agent/Customer profanity using a trained TF-IDF + calibrated linear model."""

    def __init__(
        self,
        pipeline: Pipeline | None = None,
        model_path: str | Path = DEFAULT_PROFANITY_MODEL_PATH,
        threshold: float = 0.5,
    ) -> None:
        self.threshold = threshold
        if pipeline is not None:
            self.pipeline = pipeline
        else:
            path = Path(model_path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Trained ML profanity model not found at '{path}'. "
                    "Run `uv run python scripts/train_ml.py` first."
                )
            bundle = joblib.load(path)
            self.pipeline = bundle["pipeline"]
            self.threshold = float(bundle.get("threshold", threshold))

    def detect(self, conversation: Conversation) -> DetectionResult:
        """Score every utterance and aggregate positive hits per speaker."""
        start = time.perf_counter()

        texts = [normalize_utterance_text(u.text) for u in conversation.utterances]
        probs = np.asarray(self.pipeline.predict_proba(texts))[:, 1]

        snippets: list[EvidenceSnippet] = []
        speakers_seen: list[Speaker] = []
        speaker_max_prob: dict[Speaker, float] = {"Agent": 0.0, "Customer": 0.0}

        for idx, (utt, prob) in enumerate(zip(conversation.utterances, probs)):
            p = float(prob)
            if p > speaker_max_prob[utt.speaker]:
                speaker_max_prob[utt.speaker] = p

            if p >= self.threshold:
                if utt.speaker not in speakers_seen:
                    speakers_seen.append(utt.speaker)
                snippets.append(
                    EvidenceSnippet(
                        utterance_index=idx,
                        speaker=utt.speaker,
                        text=utt.text,
                        stime=utt.stime,
                        etime=utt.etime,
                        reason=f"ML utterance profanity probability: {p:.2%}",
                    )
                )

        present = len(snippets) > 0
        max_prob = float(np.max(probs)) if len(probs) else 0.0
        confidence = round(max_prob if present else (1.0 - max_prob), 4)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 4)

        return DetectionResult(
            call_id=conversation.call_id,
            task="profanity",
            approach="ml",
            present=present,
            speakers=speakers_seen,
            snippets=snippets,
            confidence=min(1.0, max(0.0, confidence)),
            latency_ms=latency_ms,
            metadata={
                "threshold": self.threshold,
                "max_utterance_prob": round(max_prob, 4),
                "agent_max_prob": round(speaker_max_prob["Agent"], 4),
                "customer_max_prob": round(speaker_max_prob["Customer"], 4),
            },
        )
