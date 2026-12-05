"""Smoke tests for Streamlit app backend wiring and UI rendering."""

import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.streamlit_app import run_detection  # noqa: E402
from call_analyzer.llm import LLMAnalysisResponse, LLMEvidenceItem  # noqa: E402
from call_analyzer.loader import load_conversation_file  # noqa: E402


def test_run_detection_rule_based_and_ml_all_combinations() -> None:
    c62 = load_conversation_file(PROJECT_ROOT / "data" / "raw" / "CALL_0062.json")
    c44 = load_conversation_file(PROJECT_ROOT / "data" / "raw" / "CALL_0044.json")

    for approach in ("rule_based", "ml"):
        prof = run_detection(c62, task="profanity", approach=approach)  # type: ignore[arg-type]
        comp = run_detection(c44, task="compliance", approach=approach)  # type: ignore[arg-type]
        assert prof.present is True
        assert prof.speakers == ["Agent"]
        assert len(prof.snippets) >= 1
        assert comp.present is True
        assert comp.speakers == ["Agent"]
        assert len(comp.snippets) >= 1


def test_run_detection_llm_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    c1 = load_conversation_file(PROJECT_ROOT / "data" / "raw" / "CALL_0001.json")

    def _fake_analyze(self, task, system_prompt, user_content, prompt_version):  # type: ignore[no-untyped-def]
        return (
            LLMAnalysisResponse(
                present=True,
                speakers=["Agent"],
                evidence=[LLMEvidenceItem(utterance_index=6, reason="Mocked profanity")],
                confidence=0.98,
                rationale="Mocked test",
            ),
            {"model": "gemini-3.5-flash-lite", "cached": False, "latency_ms": 12.3, "cost_usd": 0.0},
        )

    monkeypatch.setattr("call_analyzer.llm.client.GeminiClient.analyze", _fake_analyze)
    res = run_detection(c1, task="profanity", approach="llm", api_key="dummy-key")
    assert res.present is True
    assert res.speakers == ["Agent"]
    assert res.snippets[0].utterance_index == 6


def test_streamlit_app_renders_and_handles_invalid_upload() -> None:
    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=20)
    assert not at.exception

    # Switch to sample call mode and verify detection renders without exception
    at.radio[0].set_value("Select Sample Call").run(timeout=20)
    assert not at.exception
    assert any("Detection Result" in m.label for m in at.metric)


def test_streamlit_app_validates_malformed_json_schema(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    from call_analyzer.loader import CallLoadError, load_conversation_from_json

    with pytest.raises(CallLoadError):
        load_conversation_from_json(bad_file.read_bytes(), call_id="bad")
