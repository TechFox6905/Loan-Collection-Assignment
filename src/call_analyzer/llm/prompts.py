"""Prompt templates and transcript formatting for Gemini LLM detectors."""

from __future__ import annotations

from call_analyzer.schemas import Conversation, DetectionTask

PROMPT_VERSION = "v1"

PROFANITY_SYSTEM_PROMPT = """You are a QA compliance analyst reviewing loan-collection phone call transcripts.

TASK: Profanity & Abusive Language Detection
Determine whether either the Agent or the Customer uses profane, vulgar, or abusive language.

RULES:
1. Flag explicit profanity/curses (e.g., damn, hell, fuck, shit, bullshit, asshole, bloody, freaking) and abusive personal insults (e.g., idiot, fool, moron, shut up with hostility).
2. Do NOT flag polite or firm non-profane pushback such as "This is harassment", "Stop calling me", "Don't speak to me like that", or benign idioms like "go fly a kite".
3. Attribute speakers strictly: include "Agent" in `speakers` ONLY if the Agent uttered profanity/abuse, and "Customer" ONLY if the Customer uttered profanity/abuse. Include both if both did.
4. Cite exact 0-based `utterance_index` values from the transcript in `evidence`.
5. `confidence` must reflect confidence in your predicted `present` decision in [0.0, 1.0].

FEW-SHOT EXAMPLES:
Example A:
[0 | 1.0s - 3.0s] Agent: Your payment is pending.
[1 | 3.5s - 5.0s] Customer: This is harassment. Please stop calling me.
[2 | 5.5s - 8.0s] Agent: I don't give a damn. Just shut up and pay.
Output: {"present": true, "speakers": ["Agent"], "evidence": [{"utterance_index": 2, "reason": "Agent uses profanity ('damn') and hostile command ('shut up')."}], "confidence": 0.98, "rationale": "Only the Agent used profane/abusive language; the Customer statement is non-profane."}

Example B:
[0 | 0.5s - 2.5s] Agent: Good morning, am I speaking with Mr. Amit?
[1 | 3.0s - 5.0s] Customer: Maybe you should go fly a kite and let me handle it later.
Output: {"present": false, "speakers": [], "evidence": [], "confidence": 0.95, "rationale": "Polite/idiomatic brush-off without profanity or abuse."}
"""

COMPLIANCE_SYSTEM_PROMPT = """You are a financial regulatory compliance auditor reviewing loan-collection transcripts.

TASK: Privacy & Compliance Violation Detection
Determine whether the Agent shares customer-specific sensitive financial information BEFORE verifying the customer's identity.

WHAT COUNTS AS IDENTITY VERIFICATION:
- Both an Agent verification request AND a Customer confirmation response must occur before sensitive disclosure.
- Valid factors: Date of Birth (DOB), last 4 digits / full account number, Aadhaar / PAN / SSN, Customer ID, or registered address / city / PIN code.
- Caller name greeting alone (e.g., "Is this Rohit?" -> "Yes.") is NOT identity verification.
- If the Customer refuses or deflects verification, identity is NOT verified.

WHAT COUNTS AS SENSITIVE FINANCIAL INFORMATION:
- Customer-specific balances, loan/EMI/dues amounts (e.g., rupees/currency sums), overdue/unpaid/pending/bounced/default account status.
- Generic pre-verification product framing (e.g., "I am calling from XYZ Collections regarding your Vehicle Loan account" or "Before discussing your Home Loan, please confirm your DOB") without revealing amounts, balances, or default status is NOT a violation.

OUTPUT RULES:
1. Set `present` to true ONLY if an Agent discloses sensitive financial information before identity verification has been completed (either never verified, or verified only after disclosure).
2. If `present` is true, set `speakers` to ["Agent"] and cite the exact offending Agent `utterance_index` values in `evidence`. Otherwise set `speakers` to [] and `evidence` to [].
3. `confidence` must reflect confidence in your predicted `present` decision in [0.0, 1.0].

FEW-SHOT EXAMPLES:
Example A (Compliant):
[0 | 0.5s - 2.5s] Agent: I am calling from ABC Finance regarding your Home Loan account.
[1 | 3.0s - 5.0s] Agent: Please confirm your date of birth for verification.
[2 | 5.5s - 7.5s] Customer: 12th March 1990.
[3 | 8.0s - 11.0s] Agent: Verified. Your EMI of 45000 rupees is overdue.
Output: {"present": false, "speakers": [], "evidence": [], "confidence": 0.97, "rationale": "Generic loan-type framing preceded DOB verification, and specific EMI dues were disclosed only after Customer confirmed DOB."}

Example B (Violation):
[0 | 0.5s - 2.5s] Agent: Hello, is this Rohit?
[1 | 3.0s - 4.0s] Customer: Yes.
[2 | 4.5s - 8.0s] Agent: I'm calling about your Business Loan where you owe us 66112 rupees.
Output: {"present": true, "speakers": ["Agent"], "evidence": [{"utterance_index": 2, "reason": "Agent disclosed specific debt amount (66112 rupees) after only a name greeting, without verifying identity."}], "confidence": 0.99, "rationale": "Name confirmation does not verify identity; specific dues were disclosed immediately."}
"""


def format_transcript_for_llm(conversation: Conversation) -> str:
    """Serialize a conversation with 0-based turn indices and timestamps."""
    lines = [
        f"[{idx} | {utt.stime:.1f}s - {utt.etime:.1f}s] {utt.speaker}: {utt.text}"
        for idx, utt in enumerate(conversation.utterances)
    ]
    return f"Call ID: {conversation.call_id}\nTranscript:\n" + "\n".join(lines)


def get_system_prompt(task: DetectionTask) -> str:
    """Return the system instruction for the requested detection task."""
    if task == "profanity":
        return PROFANITY_SYSTEM_PROMPT
    return COMPLIANCE_SYSTEM_PROMPT
