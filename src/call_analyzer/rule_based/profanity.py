"""Rule-based (regex) profanity & abusive language detector (Task 1)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from call_analyzer.schemas import Conversation, DetectionResult, EvidenceSnippet, Speaker


@dataclass(frozen=True)
class _ProfanityRule:
    name: str
    severity: str
    confidence: float
    pattern: re.Pattern[str]


_PROFANITY_RULES: tuple[_ProfanityRule, ...] = (
    _ProfanityRule(
        name="explicit_profanity",
        severity="high",
        confidence=0.95,
        pattern=re.compile(
            r"\b(?:"
            r"fuck(?:ing|ed|er|s|'s)?|"
            r"bullshit|"
            r"shit(?:ty|s)?|"
            r"assholes?|"
            r"bitch(?:es|ing|y)?|"
            r"bastards?|"
            r"motherfuckers?"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    _ProfanityRule(
        name="general_vulgarity",
        severity="medium",
        confidence=0.85,
        pattern=re.compile(
            r"\b(?:"
            r"crap(?:py)?|"
            r"piss(?:ed|ing)?|"
            r"ass"
            r")\b",
            re.IGNORECASE,
        ),
    ),
)


class RuleBasedProfanityDetector:
    """Detect profane or abusive utterances per speaker using tiered regex rules."""

    def detect(self, conversation: Conversation) -> DetectionResult:
        """Analyze a conversation for Agent-side and Customer-side profanity."""
        start = time.perf_counter()

        snippets: list[EvidenceSnippet] = []
        speakers_seen: list[Speaker] = []
        max_match_conf = 0.0
        matched_rules: list[str] = []

        for idx, utt in enumerate(conversation.utterances):
            matched_terms: list[str] = []
            utt_conf = 0.0
            utt_rules: list[str] = []

            for rule in _PROFANITY_RULES:
                found = rule.pattern.findall(utt.text)
                if found:
                    matched_terms.extend(found)
                    utt_rules.append(rule.name)
                    utt_conf = max(utt_conf, rule.confidence)

            if matched_terms:
                if utt.speaker not in speakers_seen:
                    speakers_seen.append(utt.speaker)
                max_match_conf = max(max_match_conf, utt_conf)
                matched_rules.extend(utt_rules)
                unique_terms = ", ".join(dict.fromkeys(t.lower() for t in matched_terms))
                snippets.append(
                    EvidenceSnippet(
                        utterance_index=idx,
                        speaker=utt.speaker,
                        text=utt.text,
                        stime=utt.stime,
                        etime=utt.etime,
                        reason=f"Matched profanity/abusive terms ({', '.join(dict.fromkeys(utt_rules))}): {unique_terms}",
                        matched_text=unique_terms,
                    )
                )

        present = len(snippets) > 0
        confidence = (
            min(0.99, round(max_match_conf + 0.01 * max(0, len(snippets) - 1), 4))
            if present
            else 0.92
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 4)

        return DetectionResult(
            call_id=conversation.call_id,
            task="profanity",
            approach="rule_based",
            present=present,
            speakers=speakers_seen,
            snippets=snippets,
            confidence=confidence,
            latency_ms=latency_ms,
            metadata={"matched_rules": sorted(set(matched_rules))},
        )


def detect_profanity(conversation: Conversation) -> DetectionResult:
    """Convenience wrapper for RuleBasedProfanityDetector."""
    return RuleBasedProfanityDetector().detect(conversation)
