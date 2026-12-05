"""Offline mocked unit tests for Gemini LLM detectors, caching, retries, and cost logging."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from call_analyzer.llm import (
    GeminiClient,
    GeminiComplianceDetector,
    GeminiProfanityDetector,
    LLMAnalysisResponse,
    LLMEvidenceItem,
    MissingAPIKeyError,
    estimate_cost_usd,
)
from call_analyzer.llm.prompts import format_transcript_for_llm
from call_analyzer.schemas import Conversation, Utterance


def _make_conv(call_id: str, turns: list[tuple[str, str]]) -> Conversation:
    return Conversation(
        call_id=call_id,
        utterances=[
            Utterance(speaker=spk, text=txt, stime=float(i * 3), etime=float(i * 3 + 2))
            for i, (spk, txt) in enumerate(turns)
        ],
    )


class _FakeModels:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.call_count = 0

    def generate_content(self, **kwargs: object) -> object:
        self.call_count += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeSDKClient:
    def __init__(self, responses: list[object]) -> None:
        self.models = _FakeModels(responses)


def _fake_api_response(parsed: LLMAnalysisResponse | None = None, text: str | None = None) -> object:
    usage = SimpleNamespace(
        prompt_token_count=400,
        candidates_token_count=60,
        thoughts_token_count=40,
    )
    return SimpleNamespace(parsed=parsed, text=text, usage_metadata=usage)


def test_missing_api_key_raises_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    client = GeminiClient(api_key=None, cache_dir=tmp_path, use_cache=False, env_file=None)
    det = GeminiProfanityDetector(client=client)

    conv = _make_conv("NO_KEY", [("Agent", "Hello.")])
    with pytest.raises(MissingAPIKeyError):
        det.detect(conv)


def test_loads_api_key_and_model_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('GEMINI_API_KEY="from-dotenv"\nGEMINI_MODEL=gemini-3.8-flash\n', encoding="utf-8")

    client = GeminiClient(cache_dir=tmp_path, env_file=env_file)
    assert client.api_key == "from-dotenv"
    assert client.model == "gemini-3.8-flash"


def test_estimate_cost_usd_for_configured_and_unknown_models() -> None:
    assert estimate_cost_usd("gemini-3.8-flash", 1_000_000, 1_000_000) == pytest.approx(4.50)
    assert estimate_cost_usd("gemini-3.5-flash-lite", 1_000_000, 1_000_000) == pytest.approx(2.80)
    # Unknown model falls back cleanly to default model rates instead of raising KeyError
    assert estimate_cost_usd("custom-gemini-model", 1_000_000, 1_000_000) == pytest.approx(2.80)


def test_format_transcript_contains_indices_and_timestamps() -> None:
    conv = _make_conv("FMT", [("Agent", "Hello"), ("Customer", "Hi")])
    formatted = format_transcript_for_llm(conv)
    assert "[0 | 0.0s - 2.0s] Agent: Hello" in formatted
    assert "[1 | 3.0s - 5.0s] Customer: Hi" in formatted


def test_gemini_profanity_detector_caching_and_cost(tmp_path: Path) -> None:
    resp_obj = LLMAnalysisResponse(
        present=True,
        speakers=["Customer"],
        evidence=[
            LLMEvidenceItem(utterance_index=1, reason="Explicit profanity."),
            LLMEvidenceItem(utterance_index=99, reason="Out of bounds should be ignored."),
        ],
        confidence=0.97,
        rationale="Customer used profanity.",
    )
    fake_sdk = _FakeSDKClient([_fake_api_response(parsed=resp_obj)])
    client = GeminiClient(
        api_key="dummy-key",
        model="gemini-3.8-flash",
        cache_dir=tmp_path,
        use_cache=True,
        sdk_client=fake_sdk,
        env_file=None,
    )
    det = GeminiProfanityDetector(client=client)
    conv = _make_conv("LLM_P1", [("Agent", "Good morning."), ("Customer", "Go to hell.")])

    res1 = det.detect(conv)
    assert res1.present is True
    assert res1.speakers == ["Customer"]
    assert len(res1.snippets) == 1
    assert res1.snippets[0].utterance_index == 1
    assert res1.metadata["cached"] is False
    assert res1.metadata["input_tokens"] == 400
    assert res1.metadata["output_tokens"] == 100
    assert res1.metadata["cost_usd"] == pytest.approx(estimate_cost_usd("gemini-3.8-flash", 400, 100))
    assert fake_sdk.models.call_count == 1

    # Second identical call hits local disk cache without invoking SDK
    res2 = det.detect(conv)
    assert res2.present is True
    assert res2.metadata["cached"] is True
    assert fake_sdk.models.call_count == 1


def test_gemini_compliance_detector_raw_json_fallback_and_retries(tmp_path: Path) -> None:
    raw_json = json.dumps(
        {
            "present": True,
            "speakers": ["Agent"],
            "evidence": [
                {"utterance_index": 2, "reason": "Disclosed EMI before verification."},
            ],
            "confidence": 0.99,
            "rationale": "No DOB/ID check occurred prior to EMI disclosure.",
        }
    )
    fake_sdk = _FakeSDKClient(
        [
            RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 0.01s."),
            _fake_api_response(parsed=None, text=raw_json),
        ]
    )
    client = GeminiClient(
        api_key="dummy-key",
        model="gemini-3.5-flash-lite",
        cache_dir=tmp_path,
        use_cache=True,
        max_retries=2,
        retry_backoff_sec=0.0,
        sdk_client=fake_sdk,
        env_file=None,
    )
    det = GeminiComplianceDetector(client=client)
    conv = _make_conv(
        "LLM_C1",
        [
            ("Agent", "Hello, is this Amit?"),
            ("Customer", "Yes."),
            ("Agent", "Your EMI of 35000 rupees is overdue."),
        ],
    )

    res = det.detect(conv)
    assert fake_sdk.models.call_count == 2
    assert res.task == "compliance"
    assert res.approach == "llm"
    assert res.present is True
    assert res.speakers == ["Agent"]
    assert res.snippets[0].utterance_index == 2
    assert res.confidence == pytest.approx(0.99)
