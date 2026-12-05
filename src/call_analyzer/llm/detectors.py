"""Gemini LLM detectors for Task 1 (Profanity) and Task 2 (Compliance Violation)."""

from __future__ import annotations

import time

from call_analyzer.llm.client import GeminiClient
from call_analyzer.llm.prompts import (
    PROMPT_VERSION,
    format_transcript_for_llm,
    get_system_prompt,
)
from call_analyzer.schemas import (
    Conversation,
    DetectionResult,
    DetectionTask,
    EvidenceSnippet,
    Speaker,
)


class _BaseGeminiDetector:
    """Shared structured-output detector parameterized by task."""

    def __init__(
        self,
        task: DetectionTask,
        client: GeminiClient | None = None,
    ) -> None:
        self.task = task
        self.client = client or GeminiClient()

    def detect(self, conversation: Conversation) -> DetectionResult:
        """Analyze a conversation with Gemini and map response back to DetectionResult."""
        start = time.perf_counter()
        transcript = format_transcript_for_llm(conversation)
        system_prompt = get_system_prompt(self.task)

        llm_resp, meta = self.client.analyze(
            task=self.task,
            system_prompt=system_prompt,
            user_content=transcript,
            prompt_version=PROMPT_VERSION,
        )

        num_utterances = len(conversation.utterances)
        snippets: list[EvidenceSnippet] = []
        seen_indices: set[int] = set()
        evidence_speakers: list[Speaker] = []

        for item in llm_resp.evidence:
            idx = item.utterance_index
            if 0 <= idx < num_utterances and idx not in seen_indices:
                seen_indices.add(idx)
                utt = conversation.utterances[idx]
                if self.task == "compliance" and utt.speaker != "Agent":
                    continue
                if utt.speaker not in evidence_speakers:
                    evidence_speakers.append(utt.speaker)
                snippets.append(
                    EvidenceSnippet(
                        utterance_index=idx,
                        speaker=utt.speaker,
                        text=utt.text,
                        stime=utt.stime,
                        etime=utt.etime,
                        reason=item.reason or llm_resp.rationale,
                    )
                )

        if not llm_resp.present:
            speakers: list[Speaker] = []
            snippets = []
        elif self.task == "compliance":
            speakers = ["Agent"]
        else:
            speakers = evidence_speakers or list(dict.fromkeys(llm_resp.speakers))

        wall_ms = round((time.perf_counter() - start) * 1000.0, 4)
        latency_ms = float(meta.get("latency_ms", wall_ms))

        return DetectionResult(
            call_id=conversation.call_id,
            task=self.task,
            approach="llm",
            present=llm_resp.present,
            speakers=speakers,
            snippets=snippets,
            confidence=round(float(llm_resp.confidence), 4),
            latency_ms=latency_ms,
            metadata=meta,
        )


class GeminiProfanityDetector(_BaseGeminiDetector):
    """Gemini structured-output detector for Task 1 (Profanity Detection)."""

    def __init__(self, client: GeminiClient | None = None) -> None:
        super().__init__(task="profanity", client=client)


class GeminiComplianceDetector(_BaseGeminiDetector):
    """Gemini structured-output detector for Task 2 (Compliance Violation)."""

    def __init__(self, client: GeminiClient | None = None) -> None:
        super().__init__(task="compliance", client=client)
