"""CLI script to evaluate one or more detection approaches against ground truth."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from call_analyzer.evaluation import (
    get_detector,
    load_ground_truth,
    run_task_benchmark,
    save_benchmark_outputs,
)
from call_analyzer.loader import load_conversations_from_dir
from call_analyzer.schemas import DetectionApproach, DetectionTask

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_LABELS_PATH = PROJECT_ROOT / "data" / "annotations" / "labels.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "results"


def _resolve_approaches(arg: str) -> list[DetectionApproach]:
    if arg == "all":
        return ["rule_based", "ml", "llm"]
    return [arg]  # type: ignore[list-item]


def _resolve_tasks(arg: str) -> list[DetectionTask]:
    if arg == "all":
        return ["profanity", "compliance"]
    return [arg]  # type: ignore[list-item]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run call-analyzer evaluation benchmark.")
    parser.add_argument(
        "--approaches",
        default="rule_based",
        choices=["rule_based", "ml", "llm", "all"],
        help="Which detection approach(es) to benchmark.",
    )
    parser.add_argument(
        "--tasks",
        default="all",
        choices=["profanity", "compliance", "all"],
        help="Which task(s) to evaluate.",
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--labels-path", type=Path, default=DEFAULT_LABELS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--llm-delay",
        type=float,
        default=4.2,
        help="Minimum seconds between live Gemini API calls (default 4.2s for 15 RPM free tier).",
    )
    args = parser.parse_args()

    conversations = load_conversations_from_dir(args.raw_dir)
    ground_truth = load_ground_truth(args.labels_path)

    reports = []
    for task in _resolve_tasks(args.tasks):
        for approach in _resolve_approaches(args.approaches):
            custom_detector = (
                get_detector("llm", task, llm_min_interval_sec=args.llm_delay)
                if approach == "llm"
                else None
            )
            report = run_task_benchmark(
                conversations,
                ground_truth,
                task=task,
                approach=approach,
                detector=custom_detector,
            )
            reports.append(report)

            overall = report["metrics"]["overall"]
            op = report["metrics"]["operational"]
            print(
                f"[{task:10s} | {approach:10s} | {report['evaluation_mode']}] "
                f"Acc={overall['accuracy']:.4f} P={overall['precision']:.4f} "
                f"R={overall['recall']:.4f} F1={overall['f1']:.4f} "
                f"(TP={overall['tp']}, FP={overall['fp']}, FN={overall['fn']}, TN={overall['tn']}) "
                f"AvgLat={op['avg_latency_ms']:.3f}ms Cost/1k=${op['cost_per_1k_calls_usd']:.4f}"
            )
            if task == "profanity":
                ag = report["metrics"]["agent"]
                cu = report["metrics"]["customer"]
                print(
                    f"  Speaker breakdown -> Agent F1={ag['f1']:.4f} | "
                    f"Customer F1={cu['f1']:.4f} | "
                    f"Exact Speaker-Set Acc={report['metrics']['exact_speaker_set_accuracy']:.4f}"
                )

    json_paths, csv_path = save_benchmark_outputs(reports, args.output_dir)
    print(f"\nSaved {len(json_paths)} detailed JSON report(s) and summary CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
