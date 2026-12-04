"""JSON ingestion and schema validation utilities for call transcripts."""

import json
from pathlib import Path

from pydantic import ValidationError

from call_analyzer.schemas import Conversation


class CallLoadError(ValueError):
    """Raised when a conversation JSON payload cannot be parsed or validated."""


def load_conversation_from_json(
    raw_json: str | bytes,
    call_id: str,
) -> Conversation:
    """Parse and validate a single conversation JSON payload."""
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise CallLoadError(f"Invalid JSON for '{call_id}': {exc.msg}") from exc

    if not isinstance(payload, list):
        raise CallLoadError(
            f"Invalid conversation schema for '{call_id}': expected a JSON array of utterances."
        )

    try:
        return Conversation(call_id=call_id, utterances=payload)
    except ValidationError as exc:
        raise CallLoadError(
            f"Schema validation failed for '{call_id}': {exc.errors()[0]['msg']}"
        ) from exc


def load_conversation_file(path: str | Path) -> Conversation:
    """Load and validate one conversation JSON file using its stem as Call ID."""
    file_path = Path(path)
    if not file_path.is_file():
        raise CallLoadError(f"Conversation file not found: {file_path}")

    raw_text = file_path.read_text(encoding="utf-8")
    return load_conversation_from_json(raw_text, call_id=file_path.stem)


def load_conversations_from_dir(directory: str | Path) -> list[Conversation]:
    """Load all *.json conversation files in a directory sorted by filename."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise CallLoadError(f"Conversation directory not found: {dir_path}")

    json_files = sorted(dir_path.glob("*.json"))
    if not json_files:
        raise CallLoadError(f"No JSON conversation files found in: {dir_path}")

    return [load_conversation_file(file_path) for file_path in json_files]
