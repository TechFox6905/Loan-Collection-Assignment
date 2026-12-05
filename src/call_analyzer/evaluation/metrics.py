"""Classification, speaker-attribution, and operational metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel

from call_analyzer.schemas import DetectionResult, Speaker


class BinaryMetrics(BaseModel):
    """Confusion-matrix counts and derived classification metrics."""

    total: int
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    fp_call_ids: list[str]
    fn_call_ids: list[str]


def compute_binary_metrics(
    y_true: list[bool],
    y_pred: list[bool],
    call_ids: list[str] | None = None,
) -> BinaryMetrics:
    """Compute Accuracy, Precision, Recall, F1, and FP/FN call IDs for binary targets."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if call_ids is not None and len(call_ids) != len(y_true):
        raise ValueError("call_ids must match the length of y_true.")

    ids = call_ids if call_ids is not None else [str(i) for i in range(len(y_true))]

    tp = fp = tn = fn = 0
    fp_ids: list[str] = []
    fn_ids: list[str] = []

    for cid, truth, pred in zip(ids, y_true, y_pred):
        if truth and pred:
            tp += 1
        elif not truth and pred:
            fp += 1
            fp_ids.append(cid)
        elif truth and not pred:
            fn += 1
            fn_ids.append(cid)
        else:
            tn += 1

    total = len(y_true)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return BinaryMetrics(
        total=total,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=round(accuracy, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        fp_call_ids=fp_ids,
        fn_call_ids=fn_ids,
    )


def compute_operational_metrics(results: list[DetectionResult]) -> dict[str, float]:
    """Summarize latency (ms) and API token/cost usage across detection results."""
    if not results:
        return {
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "total_cost_usd": 0.0,
            "cost_per_1k_calls_usd": 0.0,
            "total_input_tokens": 0.0,
            "total_output_tokens": 0.0,
        }

    latencies = [float(r.latency_ms) for r in results]
    costs = [float(r.metadata.get("cost_usd", 0.0)) for r in results]
    in_tokens = [float(r.metadata.get("input_tokens", 0)) for r in results]
    out_tokens = [float(r.metadata.get("output_tokens", 0)) for r in results]

    total_cost = sum(costs)
    cost_per_1k = (total_cost / len(results)) * 1000.0

    return {
        "avg_latency_ms": round(float(np.mean(latencies)), 4),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 4),
        "total_cost_usd": round(total_cost, 6),
        "cost_per_1k_calls_usd": round(cost_per_1k, 4),
        "total_input_tokens": float(sum(in_tokens)),
        "total_output_tokens": float(sum(out_tokens)),
    }


def _align_by_call_id(
    ground_truth: list[dict[str, Any]],
    results: list[DetectionResult],
) -> list[tuple[dict[str, Any], DetectionResult]]:
    result_map = {r.call_id: r for r in results}
    if len(result_map) != len(results):
        raise ValueError("Duplicate call_id entries found in detection results.")

    aligned: list[tuple[dict[str, Any], DetectionResult]] = []
    for row in ground_truth:
        cid = row["call_id"]
        if cid not in result_map:
            raise ValueError(f"Missing detection result for call_id '{cid}'.")
        aligned.append((row, result_map[cid]))
    return aligned


def _true_profanity_speakers(row: dict[str, Any]) -> set[Speaker]:
    speakers: set[Speaker] = set()
    if row["agent_profanity"]:
        speakers.add("Agent")
    if row["customer_profanity"]:
        speakers.add("Customer")
    return speakers


def evaluate_profanity_results(
    ground_truth: list[dict[str, Any]],
    results: list[DetectionResult],
) -> dict[str, Any]:
    """Evaluate Task 1 call-level and speaker-level profanity predictions."""
    aligned = _align_by_call_id(ground_truth, results)
    call_ids = [row["call_id"] for row, _ in aligned]

    overall = compute_binary_metrics(
        y_true=[bool(row["profanity_present"]) for row, _ in aligned],
        y_pred=[res.present for _, res in aligned],
        call_ids=call_ids,
    )
    agent = compute_binary_metrics(
        y_true=[bool(row["agent_profanity"]) for row, _ in aligned],
        y_pred=["Agent" in res.speakers for _, res in aligned],
        call_ids=call_ids,
    )
    customer = compute_binary_metrics(
        y_true=[bool(row["customer_profanity"]) for row, _ in aligned],
        y_pred=["Customer" in res.speakers for _, res in aligned],
        call_ids=call_ids,
    )

    exact_speaker_matches = sum(
        _true_profanity_speakers(row) == set(res.speakers) for row, res in aligned
    )
    exact_speaker_acc = round(exact_speaker_matches / len(aligned), 4) if aligned else 0.0

    return {
        "overall": overall.model_dump(),
        "agent": agent.model_dump(),
        "customer": customer.model_dump(),
        "exact_speaker_set_accuracy": exact_speaker_acc,
        "operational": compute_operational_metrics([res for _, res in aligned]),
    }


def evaluate_compliance_results(
    ground_truth: list[dict[str, Any]],
    results: list[DetectionResult],
) -> dict[str, Any]:
    """Evaluate Task 2 compliance violation predictions."""
    aligned = _align_by_call_id(ground_truth, results)
    call_ids = [row["call_id"] for row, _ in aligned]

    overall = compute_binary_metrics(
        y_true=[bool(row["compliance_violation"]) for row, _ in aligned],
        y_pred=[res.present for _, res in aligned],
        call_ids=call_ids,
    )

    return {
        "overall": overall.model_dump(),
        "operational": compute_operational_metrics([res for _, res in aligned]),
    }
