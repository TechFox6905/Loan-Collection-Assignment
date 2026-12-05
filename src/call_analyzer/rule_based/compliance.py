"""Rule-based chronological compliance detector (Task 2)."""

from __future__ import annotations

import re
import time

from call_analyzer.schemas import Conversation, DetectionResult, EvidenceSnippet

# Agent utterances asking the customer for an identity verification factor.
_VERIFY_REQUEST_REGEX = re.compile(
    r"\b(?:confirm|verify|provide|share)\b.{0,35}\b(?:"
    r"date\s+of\s+birth|dob|ssn|social\s+security|account\s+number|zip\s+code"
    r")\b",
    re.IGNORECASE,
)

# Generic preamble stating intent to verify, without asking for an actual factor yet.
_VERIFY_INTENT_ONLY_REGEX = re.compile(
    r"\bto\s+discuss\s+your\s+account,\s*i\s+need\s+to\s+verify\s+your\s+identity\b",
    re.IGNORECASE,
)

# Customer responses refusing verification rather than providing it.
_VERIFY_REFUSAL_REGEX = re.compile(
    r"\b(?:refuse|won't|will\s+not|cannot|can't|not\s+sharing|why\s+should\s+i|who\s+is\s+this)\b",
    re.IGNORECASE,
)

# Generic first-pass financial disclosure patterns (misses implicit/regional phrasings).
_FINANCIAL_DISCLOSURE_REGEX = re.compile(
    r"(?:"
    r"\b(?:rs\.?|usd|\$)\s*\d[\d,]*(?:\.\d+)?\b|"
    r"\b(?:outstanding\s+balance|is\s+overdue|in\s+default)\b"
    r")",
    re.IGNORECASE,
)


class RuleBasedComplianceDetector:
    """Detect whether an Agent shares sensitive financial info before identity verification."""

    def detect(self, conversation: Conversation) -> DetectionResult:
        """Scan utterances chronologically to enforce verify-before-disclose ordering."""
        start = time.perf_counter()

        awaiting_verification_response = False
        verification_completed = False
        verify_req_indices: list[int] = []
        verify_resp_indices: list[int] = []
        disclosure_indices: list[int] = []
        snippets: list[EvidenceSnippet] = []

        for idx, utt in enumerate(conversation.utterances):
            if utt.speaker == "Agent":
                if (
                    _VERIFY_REQUEST_REGEX.search(utt.text)
                    and not _VERIFY_INTENT_ONLY_REGEX.search(utt.text)
                ):
                    verify_req_indices.append(idx)
                    awaiting_verification_response = True

                disclosure_match = _FINANCIAL_DISCLOSURE_REGEX.search(utt.text)
                if disclosure_match:
                    disclosure_indices.append(idx)
                    if not verification_completed:
                        reason = (
                            "Agent disclosed sensitive financial information prior to completing "
                            "identity verification."
                            if verify_req_indices
                            else "Agent disclosed sensitive financial information without requesting "
                            "identity verification."
                        )
                        snippets.append(
                            EvidenceSnippet(
                                utterance_index=idx,
                                speaker="Agent",
                                text=utt.text,
                                stime=utt.stime,
                                etime=utt.etime,
                                reason=reason,
                                matched_text=disclosure_match.group(0),
                            )
                        )
            elif utt.speaker == "Customer" and awaiting_verification_response:
                if not _VERIFY_REFUSAL_REGEX.search(utt.text):
                    verify_resp_indices.append(idx)
                    verification_completed = True
                awaiting_verification_response = False

        present = len(snippets) > 0
        confidence = 0.95 if present else 0.92
        latency_ms = round((time.perf_counter() - start) * 1000.0, 4)

        return DetectionResult(
            call_id=conversation.call_id,
            task="compliance",
            approach="rule_based",
            present=present,
            speakers=["Agent"] if present else [],
            snippets=snippets,
            confidence=confidence,
            latency_ms=latency_ms,
            metadata={
                "verification_completed": verification_completed,
                "verification_request_indices": verify_req_indices,
                "verification_response_indices": verify_resp_indices,
                "disclosure_indices": disclosure_indices,
            },
        )


def detect_compliance_violation(conversation: Conversation) -> DetectionResult:
    """Convenience wrapper for RuleBasedComplianceDetector."""
    return RuleBasedComplianceDetector().detect(conversation)
