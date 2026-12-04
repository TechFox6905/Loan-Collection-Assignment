"""EDA, ground-truth annotation generator, and structural validator for the 100 calls."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedKFold

from call_analyzer.loader import load_conversations_from_dir
from call_analyzer.schemas import Conversation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ANNOTATIONS_DIR = PROJECT_ROOT / "data" / "annotations"
LABELS_PATH = ANNOTATIONS_DIR / "labels.json"
SPLITS_PATH = ANNOTATIONS_DIR / "splits.json"

# Ground-truth annotation patterns derived from full inspection of all 790 utterances.
_PROFANITY_PATTERN = re.compile(
    r"\b("
    r"damn|hell|fuck(?:'s)?|shit|bullshit|assholes?|ass|bloody|freaking|idiots?|fools?"
    r")\b",
    re.IGNORECASE,
)

_VERIFY_REQUEST_PATTERN = re.compile(
    r"\b("
    r"confirm your date of birth|"
    r"confirm the last four digits|"
    r"verify the last four digits|"
    r"registered address city|"
    r"confirm your customer id|"
    r"confirm your identity"
    r")\b",
    re.IGNORECASE,
)

_FINANCIAL_DISCLOSURE_PATTERN = re.compile(
    r"("
    r"\b\d+\s+rupees\b|"
    r"\byour\s+emi\s+is\s+bounced\b|"
    r"\baccount\s+is\s+seriously\s+overdue\b|"
    r"\bin\s+default\b"
    r")",
    re.IGNORECASE,
)

_EXCLUDE_VERIFY_REQUEST_EXACT = {
    "to discuss your account, i need to verify your identity.",
}


def _is_verify_request(speaker: str, text: str) -> bool:
    if speaker != "Agent":
        return False
    lowered = text.lower()
    if any(phrase in lowered for phrase in _EXCLUDE_VERIFY_REQUEST_EXACT):
        return False
    return bool(_VERIFY_REQUEST_PATTERN.search(text))


def _is_financial_disclosure(speaker: str, text: str) -> bool:
    return speaker == "Agent" and bool(_FINANCIAL_DISCLOSURE_PATTERN.search(text))


def annotate_conversation(conv: Conversation) -> dict:
    """Produce verified ground-truth labels for one conversation."""
    agent_profanity_idx: list[int] = []
    customer_profanity_idx: list[int] = []
    verify_req_idx: list[int] = []
    verify_resp_idx: list[int] = []
    disclosure_idx: list[int] = []
    violation_idx: list[int] = []

    awaiting_verification_response = False
    verification_completed = False

    for idx, utt in enumerate(conv.utterances):
        if _PROFANITY_PATTERN.search(utt.text):
            if utt.speaker == "Agent":
                agent_profanity_idx.append(idx)
            else:
                customer_profanity_idx.append(idx)

        if _is_verify_request(utt.speaker, utt.text):
            verify_req_idx.append(idx)
            awaiting_verification_response = True
        elif utt.speaker == "Customer" and awaiting_verification_response:
            verify_resp_idx.append(idx)
            verification_completed = True
            awaiting_verification_response = False

        if _is_financial_disclosure(utt.speaker, utt.text):
            disclosure_idx.append(idx)
            if not verification_completed:
                violation_idx.append(idx)

    agent_profanity = len(agent_profanity_idx) > 0
    customer_profanity = len(customer_profanity_idx) > 0

    return {
        "call_id": conv.call_id,
        "num_utterances": len(conv.utterances),
        "profanity_present": agent_profanity or customer_profanity,
        "agent_profanity": agent_profanity,
        "customer_profanity": customer_profanity,
        "agent_profanity_indices": agent_profanity_idx,
        "customer_profanity_indices": customer_profanity_idx,
        "compliance_violation": len(violation_idx) > 0,
        "verification_request_indices": verify_req_idx,
        "verification_response_indices": verify_resp_idx,
        "disclosure_indices": disclosure_idx,
        "violation_indices": violation_idx,
    }


def build_stratified_splits(labels: list[dict], n_splits: int = 5, seed: int = 42) -> dict:
    """Create reproducible 5-fold stratified splits across combined task labels."""
    call_ids = [row["call_id"] for row in labels]
    strata = [
        f"ap={int(r['agent_profanity'])}_cp={int(r['customer_profanity'])}_cv={int(r['compliance_violation'])}"
        for r in labels
    ]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: dict[str, dict] = {}
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(call_ids, strata)):
        folds[f"fold_{fold_idx}"] = {
            "train_call_ids": [call_ids[i] for i in train_idx],
            "val_call_ids": [call_ids[i] for i in val_idx],
        }

    return {
        "n_splits": n_splits,
        "random_state": seed,
        "stratification": "joint_(agent_profanity,customer_profanity,compliance_violation)",
        "folds": folds,
    }


def print_eda_summary(conversations: list[Conversation], labels: list[dict]) -> None:
    """Print dataset and label distribution statistics."""
    utt_counts = [len(c.utterances) for c in conversations]
    durations = [c.duration_seconds for c in conversations]
    speaker_counts = Counter(u.speaker for c in conversations for u in c.utterances)

    total_calls = len(labels)
    prof_any = sum(r["profanity_present"] for r in labels)
    prof_agent = sum(r["agent_profanity"] for r in labels)
    prof_cust = sum(r["customer_profanity"] for r in labels)
    prof_both = sum(r["agent_profanity"] and r["customer_profanity"] for r in labels)
    comp_viol = sum(r["compliance_violation"] for r in labels)
    joint_strata = Counter(
        (r["agent_profanity"], r["customer_profanity"], r["compliance_violation"])
        for r in labels
    )

    print("=== Dataset EDA Summary ===")
    print(f"Total calls: {total_calls}")
    print(f"Total utterances: {sum(utt_counts)} (min={min(utt_counts)}, max={max(utt_counts)}, mean={sum(utt_counts)/total_calls:.2f})")
    print(f"Speaker utterances: {dict(speaker_counts)}")
    print(f"Call duration (s): min={min(durations):.1f}, max={max(durations):.1f}, mean={sum(durations)/total_calls:.2f}")
    print("\n=== Ground-Truth Label Distribution ===")
    print(f"Task 1 - Profanity Present (any): {prof_any}/{total_calls} ({prof_any/total_calls:.1%})")
    print(f"  Agent profanity:    {prof_agent}/{total_calls}")
    print(f"  Customer profanity: {prof_cust}/{total_calls}")
    print(f"  Both speakers:      {prof_both}/{total_calls}")
    print(f"Task 2 - Compliance Violation:    {comp_viol}/{total_calls} ({comp_viol/total_calls:.1%})")
    print(f"Joint strata counts (agent_prof, cust_prof, comp_viol): {dict(joint_strata)}")


def validate_annotations(conversations: list[Conversation], labels_data: dict, splits_data: dict) -> None:
    """Validate label integrity, index bounds, speaker consistency, and CV split disjointness."""
    conv_map = {c.call_id: c for c in conversations}
    labels = labels_data.get("calls", [])
    assert len(labels) == len(conv_map) == 100, f"Expected 100 labeled calls, got {len(labels)}"

    label_ids = {r["call_id"] for r in labels}
    assert label_ids == set(conv_map.keys()), "Mismatch between labeled call_ids and raw files"

    for row in labels:
        conv = conv_map[row["call_id"]]
        n = len(conv.utterances)
        assert row["num_utterances"] == n, f"{row['call_id']}: num_utterances mismatch"
        assert row["profanity_present"] == (row["agent_profanity"] or row["customer_profanity"])
        assert row["agent_profanity"] == (len(row["agent_profanity_indices"]) > 0)
        assert row["customer_profanity"] == (len(row["customer_profanity_indices"]) > 0)
        assert row["compliance_violation"] == (len(row["violation_indices"]) > 0)

        for idx in row["agent_profanity_indices"]:
            assert 0 <= idx < n and conv.utterances[idx].speaker == "Agent"
        for idx in row["customer_profanity_indices"]:
            assert 0 <= idx < n and conv.utterances[idx].speaker == "Customer"
        for idx in row["verification_request_indices"]:
            assert 0 <= idx < n and conv.utterances[idx].speaker == "Agent"
        for idx in row["verification_response_indices"]:
            assert 0 <= idx < n and conv.utterances[idx].speaker == "Customer"
        for idx in row["disclosure_indices"]:
            assert 0 <= idx < n and conv.utterances[idx].speaker == "Agent"
        for idx in row["violation_indices"]:
            assert idx in row["disclosure_indices"]

    folds = splits_data.get("folds", {})
    assert len(folds) == splits_data.get("n_splits") == 5
    seen_val: list[str] = []
    for fold_name, fold in folds.items():
        train_set = set(fold["train_call_ids"])
        val_set = set(fold["val_call_ids"])
        assert train_set.isdisjoint(val_set), f"{fold_name}: train/val overlap"
        assert train_set | val_set == set(conv_map.keys()), f"{fold_name}: incomplete call coverage"
        seen_val.extend(fold["val_call_ids"])

    assert len(seen_val) == 100 and set(seen_val) == set(conv_map.keys()), "Val folds must partition all 100 calls"
    print("\nValidation PASSED: all 100 calls, indices, speakers, and 5-fold splits are valid.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or validate EDA & ground-truth annotations.")
    parser.add_argument("--generate", action="store_true", help="Generate labels.json and splits.json.")
    parser.add_argument("--validate", action="store_true", help="Validate existing annotations and splits.")
    args = parser.parse_args()

    conversations = load_conversations_from_dir(RAW_DIR)

    if args.generate or (not args.validate and not LABELS_PATH.exists()):
        ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
        labels = [annotate_conversation(c) for c in conversations]
        labels_payload = {
            "version": "1.0",
            "total_calls": len(labels),
            "guidelines_ref": "data/annotations/ANNOTATION_GUIDELINES.md",
            "calls": labels,
        }
        splits_payload = build_stratified_splits(labels)

        LABELS_PATH.write_text(json.dumps(labels_payload, indent=2), encoding="utf-8")
        SPLITS_PATH.write_text(json.dumps(splits_payload, indent=2), encoding="utf-8")
        print(f"Wrote {LABELS_PATH} and {SPLITS_PATH}")
    else:
        labels_payload = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        splits_payload = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))

    print_eda_summary(conversations, labels_payload["calls"])
    validate_annotations(conversations, labels_payload, splits_payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
