# Rule-Based NLP Detection Patterns

This document covers two independent rule-based NLP detection tasks implemented using regular expressions: **Verification and Financial Disclosure Detection** and **Profanity Detection**.

---

# Task 1 — Verification and Financial Disclosure Detection

## 1. Verification Request (`_VERIFY_REQUEST_REGEX`)

Detects Agent utterances requesting identity verification information, including date of birth, last four digits, Aadhaar, PAN, account number, customer ID, and registered address.

- Uses request verbs such as `confirm`, `verify`, `provide`, and `share`, followed by an identity factor within a 45-character window.
- Includes additional alternatives for phrases such as "confirm your identity."

## 2. Verification Intent (`_VERIFY_INTENT_ONLY_REGEX`)

Detects generic statements expressing the need to verify a customer's identity without requesting a specific verification factor.

- Identifies general verification intent.
- Kept separate from actual verification requests to distinguish intent from a specific information request.

**Example:** "To discuss your account, I need to verify your identity."

## 3. Verification Refusal (`_VERIFY_REFUSAL_REGEX`)

Detects potential customer refusals to provide verification information using expressions such as "I refuse," "I won't," "I cannot," "not sharing," and "why should I?"

- Identifies explicit and indirect refusal expressions.
- Should be evaluated in the context of a preceding verification request to reduce false positives.

## 4. Financial Disclosure (`_FINANCIAL_DISCLOSURE_REGEX`)

Detects financial information in Agent utterances, including:

- **Currency amounts:** INR, Rs., rupees, USD, and dollars.
- **Payment statuses:** Bounced, failed, overdue, unpaid, and pending.
- **Loan and account statuses:** Overdue, delinquent, and in default.
- **Financial obligations:** Outstanding balances, pending EMIs, and unpaid amounts.

## 5. Implementation Notes

- `re.IGNORECASE` enables case-insensitive matching.
- `\b` enforces word boundaries.
- `\s+` matches one or more whitespace characters; `\s*` matches zero or more.
- `(?:...)` groups alternatives without capturing them.
- The 45-character window allows request verbs and identity factors to appear within a limited distance.
- These regexes identify textual candidates, not semantic meaning with certainty.
- Speaker validation and conversation-level state tracking should be handled separately.
- A regex match alone does not establish a compliance violation.

## Purpose

Provide deterministic, rule-based detection of identity verification events, verification refusals, and financial disclosure candidates in loan collection conversations.

---

# Task 2 — Rule-Based Profanity Detection

The `_PROFANITY_RULES` tuple defines three categories of profanity and abusive language. Each rule contains a name, severity level, confidence score, and compiled regular expression.

## 1. Explicit Profanity — High Severity

- **Rule name:** `explicit_profanity`
- **Severity:** High
- **Confidence:** 0.98
- Detects strong profanity and offensive terms, including variations of common swear words.
- Handles repeated characters and special characters inserted between letters to detect obfuscated profanity.

## 2. Moderate Profanity and Insults — Medium Severity

- **Rule name:** `moderate_profanity_and_insults`
- **Severity:** Medium
- **Confidence:** 0.90
- Detects moderate swear words, insults, and offensive expressions such as "damn", "crap", "idiot", "moron", and "fool".

## 3. Abusive Commands — Low Severity

- **Rule name:** `abusive_commands`
- **Severity:** Low
- **Confidence:** 0.80
- Detects hostile or disrespectful commands and expressions, including "shut up" and "screw you".

## 4. Implementation Notes

- `_ProfanityRule` stores the rule name, severity, confidence, and compiled regex pattern.
- `re.IGNORECASE` enables case-insensitive matching.
- `\b` enforces word boundaries to reduce accidental partial-word matches.
- `[\W_]*` allows non-alphanumeric characters or underscores between letters, helping detect obfuscated profanity.
- `+` allows repeated characters, while optional groups detect common word variations.
- `_PROFANITY_RULES` groups all rules into a single iterable collection that can be processed by the profanity detector.

## 5. Detection Limitations

- Regex matching does not provide semantic understanding.
- Context-dependent words, quoted language, sarcasm, and unlisted variations may produce false positives or false negatives.
- Confidence values are rule-assigned scores, not statistically calibrated probabilities.

## Purpose

Provide deterministic profanity detection with severity classification and rule-specific confidence scores.