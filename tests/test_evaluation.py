"""Unit and integration tests for evaluation metrics and benchmark runner."""

from pathlib import Path

import pytest

from call_analyzer.evaluation import (
    compute_binary_metrics,
    compute_operational_metrics,
    evaluate_compliance_results,
    evaluate_profanity_results,
    run_task_benchmark,
    save_benchmark_outputs,
)
from call_analyzer.schemas import Conversation, DetectionResult, Utterance


def test_compute_binary_metrics_exact_counts() -> None:
    y_true = [True, True, False, False]
    y_pred = [True, False, True, False]
    call_ids = ["C1", "C2", "C3", "C4"]

    m = compute_binary_metrics(y_true, y_pred, call_ids=call_ids)
    assert (m.tp, m.fn, m.fp, m.tn) == (1, 1, 1, 1)
    assert m.accuracy == pytest.approx(0.5)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.f1 == pytest.approx(0.5)
    assert m.fp_call_ids == ["C3"]
    assert m.fn_call_ids == ["C2"]


def test_compute_binary_metrics_zero_division_safe() -> None:
    m = compute_binary_metrics([False, False], [False, False])
    assert m.accuracy == pytest.approx(1.0)
    assert m.precision == pytest.approx(0.0)
    assert m.recall == pytest.approx(0.0)
    assert m.f1 == pytest.approx(0.0)


def test_evaluate_profanity_speaker_breakdown_and_operational() -> None:
    gt = [
        {"call_id": "C1", "profanity_present": True, "agent_profanity": True, "customer_profanity": False},
        {"call_id": "C2", "profanity_present": True, "agent_profanity": False, "customer_profanity": True},
        {"call_id": "C3", "profanity_present": False, "agent_profanity": False, "customer_profanity": False},
    ]
    results = [
        DetectionResult(
            call_id="C1",
            task="profanity",
            approach="rule_based",
            present=True,
            speakers=["Agent"],
            latency_ms=1.0,
            metadata={"cost_usd": 0.001, "input_tokens": 100, "output_tokens": 20},
        ),
        DetectionResult(
            call_id="C2",
            task="profanity",
            approach="rule_based",
            present=True,
            speakers=["Agent"],  # Wrong speaker attribution!
            latency_ms=3.0,
            metadata={"cost_usd": 0.002, "input_tokens": 200, "output_tokens": 30},
        ),
        DetectionResult(
            call_id="C3",
            task="profanity",
            approach="rule_based",
            present=False,
            speakers=[],
            latency_ms=2.0,
            metadata={"cost_usd": 0.001, "input_tokens": 150, "output_tokens": 25},
        ),
    ]

    report = evaluate_profanity_results(gt, results)
    assert report["overall"]["f1"] == pytest.approx(1.0)
    assert report["agent"]["fp"] == 1
    assert report["customer"]["fn"] == 1
    assert report["exact_speaker_set_accuracy"] == pytest.approx(2 / 3, abs=1e-4)

    op = compute_operational_metrics(results)
    assert op["avg_latency_ms"] == pytest.approx(2.0)
    assert op["cost_per_1k_calls_usd"] == pytest.approx((0.004 / 3) * 1000, abs=1e-3)
    assert op["total_input_tokens"] == pytest.approx(450.0)


def test_evaluate_compliance_and_save_benchmark(tmp_path: Path) -> None:
    convs = [
        Conversation(
            call_id="C1",
            utterances=[Utterance(speaker="Agent", text="Your outstanding balance is overdue.", stime=0.0, etime=2.0)],
        ),
        Conversation(
            call_id="C2",
            utterances=[Utterance(speaker="Agent", text="Please confirm your date of birth.", stime=0.0, etime=2.0)],
        ),
    ]
    gt = [
        {
            "call_id": "C1",
            "profanity_present": False,
            "agent_profanity": False,
            "customer_profanity": False,
            "compliance_violation": True,
        },
        {
            "call_id": "C2",
            "profanity_present": False,
            "agent_profanity": False,
            "customer_profanity": False,
            "compliance_violation": False,
        },
    ]

    report = run_task_benchmark(convs, gt, task="compliance", approach="rule_based")
    assert report["metrics"]["overall"]["accuracy"] == pytest.approx(1.0)
    assert report["error_cases"] == []

    comp_eval = evaluate_compliance_results(
        gt,
        [DetectionResult(**p) for p in report["predictions"]],
    )
    assert comp_eval["overall"]["f1"] == pytest.approx(1.0)

    json_paths, csv_path = save_benchmark_outputs([report], tmp_path)
    assert len(json_paths) == 1 and json_paths[0].exists()
    assert csv_path.exists()
