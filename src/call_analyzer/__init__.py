"""Core package exports for call_analyzer."""

from call_analyzer.loader import (
    CallLoadError,
    load_conversation_file,
    load_conversation_from_json,
    load_conversations_from_dir,
)
from call_analyzer.schemas import (
    Conversation,
    DetectionApproach,
    DetectionResult,
    DetectionTask,
    EvidenceSnippet,
    Speaker,
    Utterance,
)

__all__ = [
    "CallLoadError",
    "Conversation",
    "DetectionApproach",
    "DetectionResult",
    "DetectionTask",
    "EvidenceSnippet",
    "Speaker",
    "Utterance",
    "load_conversation_file",
    "load_conversation_from_json",
    "load_conversations_from_dir",
]


def main() -> None:
    """CLI entry point placeholder."""
    print("call-analyzer package initialized.")
