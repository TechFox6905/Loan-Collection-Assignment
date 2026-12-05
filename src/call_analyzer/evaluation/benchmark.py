"""Unified benchmark runner and result exporter across tasks and approaches."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from call_analyzer.evaluation.metrics import (
    evaluate_compliance_results,
    evaluate_profanity_results,
)
from call_analyzer.llm import GeminiClient, GeminiComplianceDetector, GeminiProfanityDetector
from call_analyzer.ml import MLComplianceDetector, MLProfanityDetector
from call_analyzer.rule_based import detect_compliance_violation, detect_profanity
from call_analyzer.schemas import (
    Conversation,
    DetectionApproach,
    DetectionResult,
    DetectionTask,
)

DetectorFn = Callable[[Conversation], DetectionResult]
DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[3] / "models"


def load_ground_truth(labels_path: str | Path) -> list[dict[str, Any]]:
    """Load ground-truth call annotations from labels.json."""
    path = Path(labels_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["calls"])


def get_detector(
    approach: DetectionApproach,
    task: DetectionTask,
    llm_min_interval_sec: float = 0.0,
) -> DetectorFn:
    """Resolve a callable detector for a given (approach, task) pair."""
    if approach == "rule_based":
        return detect_profanity if task == "profanity" else detect_compliance_violation
    if approach == "ml":
        detector = MLProfanityDetector() if task == "profanity" else MLComplianceDetector()
        return detector.detect
    if approach == "llm":
        client = GeminiClient(min_interval_sec=llm_min_interval_sec)
        detector = (
            GeminiProfanityDetector(client=client)
            if task == "profanity"
            else GeminiComplianceDetector(client=client)
        )
        return detector.detect
    raise NotImplementedError(
        f"Detector for approach='{approach}', task='{task}' is not implemented yet."
    )


def _load_oof_ml_detector(
    conversations: list[Conversation],
    task: DetectionTask,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> DetectorFn | None:
    """Return an OOF lookup detector if saved OOF predictions cover all evaluated calls."""
    oof_path = models_dir / f"oof_{task}.json"
    if not oof_path.is_file():
        return None
    raw_preds = json.loads(oof_path.read_text(encoding="utf-8"))
    oof_map = {item["call_id"]: DetectionResult(**item) for item in raw_preds}
    conv_ids = {c.call_id for c in conversations}
    if not conv_ids.issubset(oof_map.keys()):
        return None
    return lambda conv: oof_map[conv.call_id]


def _extract_error_cases(
    ground_truth: list[dict[str, Any]],
    results_by_id: dict[str, DetectionResult],
    task: DetectionTask,
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    for row in ground_truth:
        cid = row["call_id"]
        res = results_by_id[cid]

        if task == "profanity":
            truth_present = bool(row["profanity_present"])
            truth_speakers = [
                spk
                for spk, flag in (("Agent", row["agent_profanity"]), ("Customer", row["customer_profanity"]))
                if flag
            ]
            mismatch = (truth_present != res.present) or (set(truth_speakers) != set(res.speakers))
        else:
            truth_present = bool(row["compliance_violation"])
            truth_speakers = ["Agent"] if truth_present else []
            mismatch = truth_present != res.present

        if mismatch:
            if not truth_present and res.present:
                error_type = "FP"
            elif truth_present and not res.present:
                error_type = "FN"
            else:
                error_type = "SPEAKER_MISMATCH"

            errors.append(
                {
                    "call_id": cid,
                    "error_type": error_type,
                    "truth_present": truth_present,
                    "pred_present": res.present,
                    "truth_speakers": truth_speakers,
                    "pred_speakers": res.speakers,
                    "confidence": res.confidence,
                    "snippets": [s.model_dump() for s in res.snippets],
                }
            )
    return errors


def run_task_benchmark(
    conversations: list[Conversation],
    ground_truth: list[dict[str, Any]],
    task: DetectionTask,
    approach: DetectionApproach,
    detector: DetectorFn | None = None,
    use_oof_for_ml: bool = True,
) -> dict[str, Any]:
    """Run one detector across all conversations and evaluate against ground truth."""
    evaluation_mode = "live_inference"
    fn = detector
    if fn is None and approach == "ml" and use_oof_for_ml:
        oof_fn = _load_oof_ml_detector(conversations, task)
        if oof_fn is not None:
            fn = oof_fn
            evaluation_mode = "5fold_oof_cv"
    if fn is None:
        fn = get_detector(approach, task)

    results = [fn(conv) for conv in conversations]
    results_by_id = {r.call_id: r for r in results}

    metrics = (
        evaluate_profanity_results(ground_truth, results)
        if task == "profanity"
        else evaluate_compliance_results(ground_truth, results)
    )
    error_cases = _extract_error_cases(ground_truth, results_by_id, task)

    return {
        "task": task,
        "approach": approach,
        "evaluation_mode": evaluation_mode,
        "total_calls": len(results),
        "metrics": metrics,
        "error_cases": error_cases,
        "predictions": [r.model_dump() for r in results],
    }


def _summary_row(report: dict[str, Any]) -> dict[str, Any]:
    overall = report["metrics"]["overall"]
    op = report["metrics"]["operational"]
    row: dict[str, Any] = {
        "task": report["task"],
        "approach": report["approach"],
        "total": overall["total"],
        "tp": overall["tp"],
        "fp": overall["fp"],
        "tn": overall["tn"],
        "fn": overall["fn"],
        "accuracy": overall["accuracy"],
        "precision": overall["precision"],
        "recall": overall["recall"],
        "f1": overall["f1"],
        "avg_latency_ms": op["avg_latency_ms"],
        "p95_latency_ms": op["p95_latency_ms"],
        "cost_per_1k_calls_usd": op["cost_per_1k_calls_usd"],
    }
    if report["task"] == "profanity":
        row["agent_f1"] = report["metrics"]["agent"]["f1"]
        row["customer_f1"] = report["metrics"]["customer"]["f1"]
        row["exact_speaker_set_accuracy"] = report["metrics"]["exact_speaker_set_accuracy"]
    else:
        row["agent_f1"] = None
        row["customer_f1"] = None
        row["exact_speaker_set_accuracy"] = None
    return row


def save_benchmark_outputs(
    reports: list[dict[str, Any]],
    output_dir: str | Path,
) -> tuple[list[Path], Path]:
    """Save per-(approach, task) JSON reports and merge into summary_metrics.csv."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_paths: list[Path] = []
    new_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for report in reports:
        json_path = out_dir / f"{report['approach']}_{report['task']}.json"
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        json_paths.append(json_path)
        row = _summary_row(report)
        new_rows[(row["task"], row["approach"])] = row

    csv_path = out_dir / "summary_metrics.csv"
    merged_rows: dict[tuple[str, str], dict[str, Any]] = {}
    if csv_path.exists():
        existing_df = pd.read_csv(csv_path)
        for record in existing_df.to_dict(orient="records"):
            merged_rows[(str(record["task"]), str(record["approach"]))] = record

    merged_rows.update(new_rows)
    summary_df = pd.DataFrame(list(merged_rows.values())).sort_values(["task", "approach"])
    summary_df.to_csv(csv_path, index=False)
    return json_paths, csv_path
