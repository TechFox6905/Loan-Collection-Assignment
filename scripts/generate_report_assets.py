"""Generate official-dataset comparative analysis tables, error logs, and charts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

APPROACH_ORDER = ["rule_based", "ml", "llm"]
APPROACH_LABELS = {
    "rule_based": "Rule-Based (Regex)",
    "ml": "ML (TF-IDF + Linear)",
    "llm": "Gemini LLM",
}
TASK_LABELS = {
    "profanity": "Task 1: Profanity Detection",
    "compliance": "Task 2: Compliance Violation",
}


def _collect_error_rows(results_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for task in ("profanity", "compliance"):
        for approach in APPROACH_ORDER:
            path = results_dir / f"{approach}_{task}.json"
            if not path.is_file():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            for err in payload.get("error_cases", []):
                snippet_texts = " | ".join(
                    f"[{s['speaker']}] {s['text']}" for s in err.get("snippets", [])
                )
                rows.append(
                    {
                        "task": task,
                        "approach": approach,
                        "call_id": err["call_id"],
                        "error_type": err["error_type"],
                        "truth_present": err["truth_present"],
                        "pred_present": err["pred_present"],
                        "truth_speakers": ",".join(err.get("truth_speakers", [])),
                        "pred_speakers": ",".join(err.get("pred_speakers", [])),
                        "confidence": err.get("confidence"),
                        "snippets": snippet_texts,
                    }
                )
    return rows


def _plot_f1_and_template_cv(raw_df: pd.DataFrame, template_cv: dict, out_path: Path) -> None:
    """Compare all 3 approaches on N=100 plus ML Template-Grouped CV generalization."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
    categories = [
        "Rule-Based\n(Regex)",
        "ML\n(5-Fold OOF)",
        "ML\n(Template-CV)",
        "Gemini LLM\n(3.5-Flash-Lite)",
    ]
    x = np.arange(len(categories))
    colors = ["#4C78A8", "#F58518", "#E45756", "#54A24B"]

    for ax, task in zip(axes, ("profanity", "compliance")):
        rb_f1 = float(raw_df.loc[(raw_df["task"] == task) & (raw_df["approach"] == "rule_based"), "f1"].iloc[0])
        ml_oof_f1 = float(raw_df.loc[(raw_df["task"] == task) & (raw_df["approach"] == "ml"), "f1"].iloc[0])
        ml_tpl_f1 = float(template_cv[task]["overall"]["f1"])
        llm_f1 = float(raw_df.loc[(raw_df["task"] == task) & (raw_df["approach"] == "llm"), "f1"].iloc[0])
        vals = [rb_f1, ml_oof_f1, ml_tpl_f1, llm_f1]

        bars = ax.bar(x, vals, width=0.56, color=colors)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        ax.set_title(TASK_LABELS[task], fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(categories, fontsize=8.8)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0].set_ylabel("F1 Score", fontsize=10)
    fig.suptitle(
        "F1 Score Comparison on Official Dataset (N=100) & ML Template-Grouped Generalization",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_confusion_grid(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    for r_idx, task in enumerate(("profanity", "compliance")):
        for c_idx, approach in enumerate(APPROACH_ORDER):
            ax = axes[r_idx, c_idx]
            row = df.loc[(df["task"] == task) & (df["approach"] == approach)].iloc[0]
            cm = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])

            ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, int(row["total"])))
            for i in range(2):
                for j in range(2):
                    val = cm[i, j]
                    color = "white" if val > (int(row["total"]) * 0.45) else "black"
                    ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=13, fontweight="bold")

            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Neg", "Pred Pos"], fontsize=8)
            ax.set_yticklabels(["True Neg", "True Pos"], fontsize=8)
            ax.set_title(
                f"{APPROACH_LABELS[approach]}\nF1={row['f1']:.3f} | Acc={row['accuracy']:.3f}",
                fontsize=9.5,
                fontweight="bold",
            )
            if c_idx == 0:
                ax.set_ylabel(TASK_LABELS[task], fontsize=9.5, fontweight="bold")

    fig.suptitle("Confusion Matrices — Official Dataset (N=100)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_latency_cost(raw_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.arange(len(APPROACH_ORDER))
    width = 0.34

    prof_lat = [
        float(raw_df.loc[(raw_df["task"] == "profanity") & (raw_df["approach"] == ap), "avg_latency_ms"].iloc[0])
        for ap in APPROACH_ORDER
    ]
    comp_lat = [
        float(raw_df.loc[(raw_df["task"] == "compliance") & (raw_df["approach"] == ap), "avg_latency_ms"].iloc[0])
        for ap in APPROACH_ORDER
    ]

    b1 = ax1.bar(x - width / 2, prof_lat, width, label="Task 1: Profanity", color="#4C78A8")
    b2 = ax1.bar(x + width / 2, comp_lat, width, label="Task 2: Compliance", color="#F58518")
    ax1.set_yscale("log")
    ax1.set_ylim(0.03, 8000)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.2f}ms" if h < 10 else f"{h:.0f}ms",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([APPROACH_LABELS[ap] for ap in APPROACH_ORDER], fontsize=9)
    ax1.set_ylabel("Avg Latency per Call (ms, log scale)")
    ax1.set_title("Inference Latency Comparison", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    prof_cost = [
        float(raw_df.loc[(raw_df["task"] == "profanity") & (raw_df["approach"] == ap), "cost_per_1k_calls_usd"].iloc[0])
        for ap in APPROACH_ORDER
    ]
    comp_cost = [
        float(raw_df.loc[(raw_df["task"] == "compliance") & (raw_df["approach"] == ap), "cost_per_1k_calls_usd"].iloc[0])
        for ap in APPROACH_ORDER
    ]

    c1 = ax2.bar(x - width / 2, prof_cost, width, label="Task 1: Profanity", color="#4C78A8")
    c2 = ax2.bar(x + width / 2, comp_cost, width, label="Task 2: Compliance", color="#F58518")
    ax2.set_ylim(0, max(max(prof_cost), max(comp_cost), 0.1) * 1.25)
    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"${h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels([APPROACH_LABELS[ap] for ap in APPROACH_ORDER], fontsize=9)
    ax2.set_ylabel("Estimated API Cost per 1,000 Calls ($ USD)")
    ax2.set_title("Operational Cost Comparison", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5)

    fig.suptitle("Operational Trade-Offs: Latency & Cost (N=100 Official Calls)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(RESULTS_DIR / "summary_metrics.csv")
    template_cv = json.loads((RESULTS_DIR / "ml_template_cv_metrics.json").read_text(encoding="utf-8"))
    error_rows = _collect_error_rows(RESULTS_DIR)
    error_df = pd.DataFrame(error_rows)
    error_df.to_csv(RESULTS_DIR / "error_analysis.csv", index=False)

    comparative_payload = {
        "official_dataset_metrics": raw_df.to_dict(orient="records"),
        "ml_template_grouped_cv": template_cv,
        "error_cases": error_rows,
    }
    (RESULTS_DIR / "comparative_analysis.json").write_text(
        json.dumps(comparative_payload, indent=2),
        encoding="utf-8",
    )

    _plot_f1_and_template_cv(raw_df, template_cv, FIGURES_DIR / "f1_and_template_cv.png")
    _plot_confusion_grid(raw_df, FIGURES_DIR / "confusion_matrices_raw.png")
    _plot_latency_cost(raw_df, FIGURES_DIR / "latency_cost_tradeoff.png")

    print("=== Official Dataset Summary (N=100) ===")
    print(
        raw_df[
            ["task", "approach", "accuracy", "precision", "recall", "f1", "fp", "fn", "avg_latency_ms", "cost_per_1k_calls_usd"]
        ].to_string(index=False)
    )
    print(f"\nError cases on official dataset: {len(error_df)}")
    if not error_df.empty:
        print(error_df[["task", "approach", "call_id", "error_type"]].to_string(index=False))
    print(f"\nSaved charts to {FIGURES_DIR} and tables to {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
