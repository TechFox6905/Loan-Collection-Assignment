"""Gemini API client wrapper with structured output, retries, caching, and cost logging."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from call_analyzer.schemas import DetectionTask, Speaker

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "llm_cache"
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

# Standard Gemini Developer API text pricing.
# USD per 1M tokens (input, output).
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
}


def load_dotenv(env_path: str | Path) -> None:
    """Populate os.environ from a .env file without overriding existing variables."""
    path = Path(env_path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


class MissingAPIKeyError(RuntimeError):
    """Raised when a live Gemini API call is requested without an API key."""


class LLMEvidenceItem(BaseModel):
    """Single utterance index cited by the LLM."""

    utterance_index: int = Field(..., ge=0)
    reason: str = ""


class LLMAnalysisResponse(BaseModel):
    """Structured JSON schema returned by Gemini for both tasks."""

    present: bool
    speakers: list[Speaker] = Field(default_factory=list)
    evidence: list[LLMEvidenceItem] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str = ""


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD API cost from token counts using configured model rates."""
    fallback_rates = MODEL_PRICING_PER_1M.get(
        DEFAULT_GEMINI_MODEL,
        next(iter(MODEL_PRICING_PER_1M.values())),
    )
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, fallback_rates)
    cost = (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate
    return round(cost, 8)


class GeminiClient:
    """Thin wrapper over google-genai with caching, retries, and usage tracking."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
        use_cache: bool = True,
        max_retries: int = 5,
        retry_backoff_sec: float = 2.0,
        min_interval_sec: float | None = None,
        sdk_client: Any | None = None,
        env_file: str | Path | None = DEFAULT_ENV_FILE,
    ) -> None:
        if env_file is not None:
            load_dotenv(env_file)
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.use_cache = use_cache and (self.cache_dir is not None)
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        if min_interval_sec is not None:
            self.min_interval_sec = float(min_interval_sec)
        else:
            self.min_interval_sec = float(os.getenv("GEMINI_MIN_INTERVAL_SEC", "0.0"))
        self._last_api_call_ts: float | None = None
        self._sdk_client = sdk_client

    def _get_sdk_client(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client
        if not self.api_key:
            raise MissingAPIKeyError(
                "Gemini API key not configured. Set GEMINI_API_KEY in your environment "
                "or provide it in the Streamlit sidebar."
            )
        self._sdk_client = genai.Client(api_key=self.api_key)
        return self._sdk_client

    def _cache_path(
        self,
        task: DetectionTask,
        prompt_version: str,
        user_content: str,
    ) -> Path | None:
        if not self.use_cache or self.cache_dir is None:
            return None
        digest = hashlib.sha256(
            f"{self.model}|{task}|{prompt_version}|{user_content}".encode("utf-8")
        ).hexdigest()[:20]
        safe_model = self.model.replace("/", "_")
        return self.cache_dir / f"{task}_{safe_model}_{digest}.json"

    def analyze(
        self,
        task: DetectionTask,
        system_prompt: str,
        user_content: str,
        prompt_version: str,
    ) -> tuple[LLMAnalysisResponse, dict[str, Any]]:
        """Run structured Gemini inference (or return cached result) with usage metadata."""
        cache_file = self._cache_path(task, prompt_version, user_content)
        if cache_file is not None and cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            parsed = LLMAnalysisResponse.model_validate(cached["response"])
            meta = dict(cached["metadata"])
            meta["cached"] = True
            return parsed, meta

        client = self._get_sdk_client()
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=LLMAnalysisResponse,
        )

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            if self.min_interval_sec > 0.0 and self._last_api_call_ts is not None:
                elapsed = time.monotonic() - self._last_api_call_ts
                if elapsed < self.min_interval_sec:
                    time.sleep(self.min_interval_sec - elapsed)

            start = time.perf_counter()
            try:
                self._last_api_call_ts = time.monotonic()
                resp = client.models.generate_content(
                    model=self.model,
                    contents=user_content,
                    config=config,
                )
                latency_ms = round((time.perf_counter() - start) * 1000.0, 4)

                if getattr(resp, "parsed", None) is not None:
                    parsed = (
                        resp.parsed
                        if isinstance(resp.parsed, LLMAnalysisResponse)
                        else LLMAnalysisResponse.model_validate(resp.parsed)
                    )
                else:
                    parsed = LLMAnalysisResponse.model_validate_json(resp.text)

                usage = getattr(resp, "usage_metadata", None)
                input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
                cand_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
                thought_tokens = int(getattr(usage, "thoughts_token_count", 0) or 0)
                output_tokens = cand_tokens + thought_tokens
                cost_usd = estimate_cost_usd(self.model, input_tokens, output_tokens)

                metadata = {
                    "model": self.model,
                    "prompt_version": prompt_version,
                    "cached": False,
                    "latency_ms": latency_ms,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "thought_tokens": thought_tokens,
                    "cost_usd": cost_usd,
                    "rationale": parsed.rationale,
                }

                if cache_file is not None:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_file.write_text(
                        json.dumps(
                            {"response": parsed.model_dump(), "metadata": metadata},
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                return parsed, metadata
            except MissingAPIKeyError:
                raise
            except Exception as exc:  # pragma: no cover - exercised in retry test
                last_exc = exc
                if attempt < self.max_retries:
                    msg = str(exc)
                    delay = self.retry_backoff_sec * attempt
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                        match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
                        if match:
                            delay = max(delay, float(match.group(1)) + 1.0)
                        elif self.retry_backoff_sec > 0.0:
                            delay = max(delay, 15.0)
                    time.sleep(delay)

        raise RuntimeError(
            f"Gemini API call failed after {self.max_retries} attempts: {last_exc}"
        ) from last_exc
