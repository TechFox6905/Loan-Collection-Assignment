"""Pydantic data models for call transcripts and unified detection results."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Speaker = Literal["Agent", "Customer"]
DetectionTask = Literal["profanity", "compliance"]
DetectionApproach = Literal["rule_based", "ml", "llm"]


class Utterance(BaseModel):
    """Single spoken turn inside a loan-collection call transcript."""

    speaker: Speaker
    text: str
    stime: float = Field(..., ge=0.0)
    etime: float = Field(..., ge=0.0)

    @field_validator("text")
    @classmethod
    def _validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Utterance text must not be empty.")
        return cleaned

    @model_validator(mode="after")
    def _validate_timestamps(self) -> "Utterance":
        if self.etime < self.stime:
            raise ValueError(
                f"Utterance etime ({self.etime}) must be >= stime ({self.stime})."
            )
        return self


class Conversation(BaseModel):
    """Validated call conversation identified by Call ID."""

    call_id: str
    utterances: list[Utterance] = Field(..., min_length=1)

    @field_validator("call_id")
    @classmethod
    def _validate_call_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("call_id must not be empty.")
        return cleaned

    @property
    def duration_seconds(self) -> float:
        """Total span from start of call to latest utterance end timestamp."""
        return max(u.etime for u in self.utterances)


class EvidenceSnippet(BaseModel):
    """Transcript excerpt supporting a positive detection."""

    utterance_index: int = Field(..., ge=0)
    speaker: Speaker
    text: str
    stime: float = Field(..., ge=0.0)
    etime: float = Field(..., ge=0.0)
    reason: str = ""
    matched_text: str | None = None


class DetectionResult(BaseModel):
    """Unified output returned by Rule-Based, ML, and LLM detectors."""

    call_id: str
    task: DetectionTask
    approach: DetectionApproach
    present: bool
    speakers: list[Speaker] = Field(default_factory=list)
    snippets: list[EvidenceSnippet] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def result_label(self) -> str:
        """Human-readable status matching assignment UI specification."""
        return "Present" if self.present else "Not Present"
