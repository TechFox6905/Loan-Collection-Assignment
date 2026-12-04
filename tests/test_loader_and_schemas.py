"""Unit and dataset validation tests for schemas and JSON loader."""

import json
from pathlib import Path

import pytest

from call_analyzer.loader import (
    CallLoadError,
    load_conversation_file,
    load_conversation_from_json,
    load_conversations_from_dir,
)
from call_analyzer.schemas import DetectionResult, EvidenceSnippet

RAW_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_load_valid_json_payload() -> None:
    payload = json.dumps(
        [
            {"speaker": "Agent", "text": "Hello, is this Amit?", "stime": 0.0, "etime": 2.5},
            {"speaker": "Customer", "text": "Yes, speaking.", "stime": 3.0, "etime": 4.2},
        ]
    )
    conv = load_conversation_from_json(payload, call_id="TEST_001")
    assert conv.call_id == "TEST_001"
    assert len(conv.utterances) == 2
    assert conv.utterances[0].speaker == "Agent"
    assert conv.duration_seconds == pytest.approx(4.2)


@pytest.mark.parametrize(
    "bad_payload",
    [
        "{not json",
        "{}",
        "[]",
        json.dumps([{"speaker": "Bot", "text": "Hi", "stime": 0.0, "etime": 1.0}]),
        json.dumps([{"speaker": "Agent", "text": "   ", "stime": 0.0, "etime": 1.0}]),
        json.dumps([{"speaker": "Agent", "text": "Hi", "stime": 5.0, "etime": 2.0}]),
        json.dumps([{"speaker": "Agent", "text": "Hi", "stime": -1.0, "etime": 2.0}]),
        json.dumps([{"speaker": "Agent", "stime": 0.0, "etime": 1.0}]),
    ],
)
def test_load_invalid_json_raises_call_load_error(bad_payload: str) -> None:
    with pytest.raises(CallLoadError):
        load_conversation_from_json(bad_payload, call_id="BAD_CALL")


def test_load_missing_file_and_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(CallLoadError):
        load_conversation_file(tmp_path / "missing.json")
    with pytest.raises(CallLoadError):
        load_conversations_from_dir(tmp_path)


def test_detection_result_label_and_confidence_bounds() -> None:
    snippet = EvidenceSnippet(
        utterance_index=0,
        speaker="Agent",
        text="Test snippet",
        stime=0.0,
        etime=1.5,
        reason="Test reason",
    )
    positive = DetectionResult(
        call_id="CALL_0001",
        task="profanity",
        approach="rule_based",
        present=True,
        speakers=["Agent"],
        snippets=[snippet],
        confidence=0.95,
        latency_ms=1.2,
    )
    negative = DetectionResult(
        call_id="CALL_0002",
        task="compliance",
        approach="ml",
        present=False,
        confidence=0.12,
    )
    assert positive.result_label == "Present"
    assert negative.result_label == "Not Present"


def test_load_all_raw_dataset_files() -> None:
    conversations = load_conversations_from_dir(RAW_DATA_DIR)
    assert len(conversations) == 100
    assert conversations[0].call_id == "CALL_0001"
    assert conversations[-1].call_id == "CALL_0100"
    assert all(len(c.utterances) > 0 for c in conversations)
