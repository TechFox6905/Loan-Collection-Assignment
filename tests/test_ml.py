"""Unit and integration tests for ML (TF-IDF + calibrated linear) detectors."""

import json
from pathlib import Path

import joblib
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from call_analyzer.loader import load_conversations_from_dir
from call_analyzer.ml import (
    DEFAULT_COMPLIANCE_MODEL_PATH,
    DEFAULT_PROFANITY_MODEL_PATH,
    MLComplianceDetector,
    MLProfanityDetector,
)
from call_analyzer.ml.compliance import (
    build_role_pipeline,
    build_sequence_classifier,
    build_utterance_role_frame,
    compute_sequence_features,
    extract_role_dataset,
)
from call_analyzer.ml.features import compute_template_group
from call_analyzer.ml.profanity import (
    build_profanity_pipeline,
    extract_profanity_utterance_dataset,
)
from call_analyzer.schemas import Conversation, Utterance

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
LABELS_PATH = PROJECT_ROOT / "data" / "annotations" / "labels.json"


def _make_conv(call_id: str, turns: list[tuple[str, str]]) -> Conversation:
    return Conversation(
        call_id=call_id,
        utterances=[
            Utterance(speaker=spk, text=txt, stime=float(i * 3), etime=float(i * 3 + 2))
            for i, (spk, txt) in enumerate(turns)
        ],
    )


def test_template_grouped_cv_has_zero_template_leakage() -> None:
    convs = load_conversations_from_dir(RAW_DIR)
    labels = {r["call_id"]: r for r in json.loads(LABELS_PATH.read_text(encoding="utf-8"))["calls"]}

    groups = [compute_template_group(c) for c in convs]
    strata = [
        f"{int(labels[c.call_id]['agent_profanity'])}_{int(labels[c.call_id]['customer_profanity'])}_{int(labels[c.call_id]['compliance_violation'])}"
        for c in convs
    ]
    sgkf = StratifiedGroupKFold(n_splits=5)
    for tr_idx, va_idx in sgkf.split(convs, strata, groups):
        tr_templates = {groups[i] for i in tr_idx}
        va_templates = {groups[i] for i in va_idx}
        assert tr_templates.isdisjoint(va_templates)


def test_ml_profanity_pipeline_fit_save_load_roundtrip(tmp_path: Path) -> None:
    convs = [
        _make_conv("C1", [("Agent", "Hello, please verify DOB."), ("Customer", "5th July 1985.")]),
        _make_conv("C2", [("Agent", "Pay the damn money right now."), ("Customer", "Okay.")]),
        _make_conv("C3", [("Agent", "Your EMI is due."), ("Customer", "Go to hell, assholes.")]),
        _make_conv("C4", [("Agent", "Thank you, have a nice day."), ("Customer", "Bye.")]),
        _make_conv("C5", [("Agent", "Stop wasting my damn time."), ("Customer", "Sorry.")]),
        _make_conv("C6", [("Agent", "Please pay by Friday."), ("Customer", "This is bullshit.")]),
    ]
    labels = {
        "C1": {"agent_profanity_indices": [], "customer_profanity_indices": []},
        "C2": {"agent_profanity_indices": [0], "customer_profanity_indices": []},
        "C3": {"agent_profanity_indices": [], "customer_profanity_indices": [1]},
        "C4": {"agent_profanity_indices": [], "customer_profanity_indices": []},
        "C5": {"agent_profanity_indices": [0], "customer_profanity_indices": []},
        "C6": {"agent_profanity_indices": [], "customer_profanity_indices": [1]},
    }

    texts, targets, _ = extract_profanity_utterance_dataset(convs, labels)
    pipe = build_profanity_pipeline()
    pipe.fit(texts, targets)

    model_file = tmp_path / "prof.joblib"
    joblib.dump({"pipeline": pipe, "threshold": 0.5}, model_file)
    detector = MLProfanityDetector(model_path=model_file)

    res = detector.detect(_make_conv("TEST", [("Customer", "Stop this bullshit and go to hell.")]))
    assert res.approach == "ml"
    assert res.task == "profanity"
    assert res.present is True
    assert res.speakers == ["Customer"]
    assert 0.0 <= (res.confidence or 0.0) <= 1.0
    assert len(res.snippets) == 1


def test_ml_compliance_two_stage_order_sensitivity(tmp_path: Path) -> None:
    convs = [
        _make_conv(
            "OK1",
            [
                ("Agent", "Please confirm your date of birth."),
                ("Customer", "12th March 1990."),
                ("Agent", "Your EMI of 20000 rupees is pending."),
            ],
        ),
        _make_conv(
            "OK2",
            [
                ("Agent", "Please confirm the last four digits of your account."),
                ("Customer", "9074."),
                ("Agent", "Your outstanding balance is 15000 rupees."),
            ],
        ),
        _make_conv(
            "OK3",
            [
                ("Agent", "Can you confirm your registered address city?"),
                ("Customer", "Pune."),
                ("Agent", "There is an unpaid amount of 10000 rupees."),
            ],
        ),
        _make_conv(
            "V1",
            [
                ("Agent", "Hello, is this Amit?"),
                ("Customer", "Yes."),
                ("Agent", "Your Vehicle Loan shows dues of 50000 rupees."),
            ],
        ),
        _make_conv(
            "V2",
            [
                ("Agent", "Hi, looking for Karan."),
                ("Customer", "Speaking."),
                ("Agent", "Your outstanding balance is 35000 rupees."),
            ],
        ),
        _make_conv(
            "V3",
            [
                ("Agent", "Hello, is the person available?"),
                ("Customer", "Yes."),
                ("Agent", "Your Credit Card EMI of 12000 rupees has failed."),
            ],
        ),
    ]
    labels = {
        "OK1": {"verification_request_indices": [0], "verification_response_indices": [1], "disclosure_indices": [2], "compliance_violation": False},
        "OK2": {"verification_request_indices": [0], "verification_response_indices": [1], "disclosure_indices": [2], "compliance_violation": False},
        "OK3": {"verification_request_indices": [0], "verification_response_indices": [1], "disclosure_indices": [2], "compliance_violation": False},
        "V1": {"verification_request_indices": [], "verification_response_indices": [], "disclosure_indices": [2], "compliance_violation": True},
        "V2": {"verification_request_indices": [], "verification_response_indices": [], "disclosure_indices": [2], "compliance_violation": True},
        "V3": {"verification_request_indices": [], "verification_response_indices": [], "disclosure_indices": [2], "compliance_violation": True},
    }

    frame, role_targets, _ = extract_role_dataset(convs, labels)
    role_pipe = build_role_pipeline()
    role_pipe.fit(frame, role_targets)
    role_classes = list(role_pipe.classes_)

    seq_rows = []
    seq_y = []
    for conv in convs:
        probs = role_pipe.predict_proba(build_utterance_role_frame(conv))
        vec, _ = compute_sequence_features(conv, probs, role_classes)
        seq_rows.append(vec)
        seq_y.append(int(labels[conv.call_id]["compliance_violation"]))

    seq_clf = build_sequence_classifier()
    seq_clf.fit(seq_rows, seq_y)

    model_file = tmp_path / "comp.joblib"
    joblib.dump({"role_pipeline": role_pipe, "sequence_classifier": seq_clf, "threshold": 0.5}, model_file)
    detector = MLComplianceDetector(model_path=model_file)

    ok_res = detector.detect(
        _make_conv(
            "T_OK",
            [
                ("Agent", "Please confirm your date of birth."),
                ("Customer", "5th July 1985."),
                ("Agent", "Your EMI of 22000 rupees is unpaid."),
            ],
        )
    )
    viol_res = detector.detect(
        _make_conv(
            "T_VIOL",
            [
                ("Agent", "Hello, is this Rohit?"),
                ("Customer", "Yes."),
                ("Agent", "Your outstanding balance is 40000 rupees."),
            ],
        )
    )
    assert ok_res.present is False
    assert viol_res.present is True
    assert viol_res.speakers == ["Agent"]
    assert len(viol_res.snippets) >= 1


@pytest.mark.skipif(
    not (DEFAULT_PROFANITY_MODEL_PATH.is_file() and DEFAULT_COMPLIANCE_MODEL_PATH.is_file()),
    reason="Serialized ML models not generated yet.",
)
def test_saved_production_models_load_and_predict() -> None:
    prof_det = MLProfanityDetector()
    comp_det = MLComplianceDetector()

    sample = _make_conv(
        "SAMPLE_LIVE",
        [
            ("Agent", "Hello, is this Suresh?"),
            ("Customer", "Yes."),
            ("Agent", "Your EMI of 30000 rupees is unpaid."),
            ("Customer", "Oh for fuck's sake, stop calling!"),
        ],
    )
    p_res = prof_det.detect(sample)
    c_res = comp_det.detect(sample)

    assert p_res.present is True and p_res.speakers == ["Customer"]
    assert c_res.present is True and c_res.speakers == ["Agent"]
