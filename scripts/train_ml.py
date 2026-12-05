"""Train, cross-validate (5-fold & template-grouped), and serialize ML detectors."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from call_analyzer.evaluation import (
    evaluate_compliance_results,
    evaluate_profanity_results,
    load_ground_truth,
)
from call_analyzer.loader import load_conversations_from_dir
from call_analyzer.ml.compliance import (
    DEFAULT_COMPLIANCE_MODEL_PATH,
    MLComplianceDetector,
    build_role_pipeline,
    build_sequence_classifier,
    build_utterance_role_frame,
    compute_sequence_features,
    extract_role_dataset,
)
from call_analyzer.ml.features import compute_template_group
from call_analyzer.ml.profanity import (
    DEFAULT_PROFANITY_MODEL_PATH,
    MLProfanityDetector,
    build_profanity_pipeline,
    extract_profanity_utterance_dataset,
)
from call_analyzer.schemas import Conversation, DetectionResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
LABELS_PATH = PROJECT_ROOT / "data" / "annotations" / "labels.json"
SPLITS_PATH = PROJECT_ROOT / "data" / "annotations" / "splits.json"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"


def _fit_profanity_for_calls(
    train_convs: list[Conversation],
    labels_by_id: dict[str, dict],
) -> MLProfanityDetector:
    texts, targets, _ = extract_profanity_utterance_dataset(train_convs, labels_by_id)
    pipeline = build_profanity_pipeline()
    pipeline.fit(texts, targets)
    return MLProfanityDetector(pipeline=pipeline, threshold=0.5)


def _fit_compliance_for_calls(
    train_convs: list[Conversation],
    labels_by_id: dict[str, dict],
) -> MLComplianceDetector:
    """Fit Stage 1 on train_convs and Stage 2 on inner OOF Stage 1 role predictions."""
    frame_all, role_targets, call_groups = extract_role_dataset(train_convs, labels_by_id)

    # Inner CV ensures Stage 2 trains on realistic out-of-fold Stage 1 role predictions.
    conv_targets = np.array([int(labels_by_id[c.call_id]["compliance_violation"]) for c in train_convs])
    inner_splits = min(3, int(np.sum(conv_targets == 1)), int(np.sum(conv_targets == 0)))
    inner_splits = max(2, inner_splits)

    conv_id_to_idx = {c.call_id: i for i, c in enumerate(train_convs)}
    sgkf = StratifiedGroupKFold(n_splits=inner_splits)

    # Map call_id -> (role_probs, role_classes)
    oof_role_preds: dict[str, tuple[np.ndarray, list[str]]] = {}
    utterance_call_y = [int(labels_by_id[cid]["compliance_violation"]) for cid in call_groups]

    for tr_u_idx, va_u_idx in sgkf.split(frame_all, utterance_call_y, call_groups):
        fold_role_pipe = build_role_pipeline()
        fold_role_pipe.fit(frame_all.iloc[tr_u_idx], [role_targets[i] for i in tr_u_idx])
        fold_classes = list(fold_role_pipe.classes_)

        val_call_ids = sorted({call_groups[i] for i in va_u_idx})
        for cid in val_call_ids:
            conv = train_convs[conv_id_to_idx[cid]]
            c_frame = build_utterance_role_frame(conv)
            probs = np.asarray(fold_role_pipe.predict_proba(c_frame))
            oof_role_preds[cid] = (probs, fold_classes)

    seq_X = np.vstack(
        [
            compute_sequence_features(c, oof_role_preds[c.call_id][0], oof_role_preds[c.call_id][1])[0]
            for c in train_convs
        ]
    )
    seq_clf = build_sequence_classifier()
    seq_clf.fit(seq_X, conv_targets)

    final_role_pipe = build_role_pipeline()
    final_role_pipe.fit(frame_all, role_targets)
    return MLComplianceDetector(
        role_pipeline=final_role_pipe,
        sequence_classifier=seq_clf,
        threshold=0.5,
    )


def _run_cv_folds(
    conversations: list[Conversation],
    labels_by_id: dict[str, dict],
    folds: list[tuple[list[str], list[str]]],
) -> tuple[list[DetectionResult], list[DetectionResult]]:
    conv_map = {c.call_id: c for c in conversations}
    prof_oof: dict[str, DetectionResult] = {}
    comp_oof: dict[str, DetectionResult] = {}

    for train_ids, val_ids in folds:
        train_convs = [conv_map[cid] for cid in train_ids]
        val_convs = [conv_map[cid] for cid in val_ids]

        prof_det = _fit_profanity_for_calls(train_convs, labels_by_id)
        comp_det = _fit_compliance_for_calls(train_convs, labels_by_id)

        for conv in val_convs:
            prof_oof[conv.call_id] = prof_det.detect(conv)
            comp_oof[conv.call_id] = comp_det.detect(conv)

    ordered_ids = [c.call_id for c in conversations]
    return [prof_oof[cid] for cid in ordered_ids], [comp_oof[cid] for cid in ordered_ids]


def main() -> int:
    conversations = load_conversations_from_dir(RAW_DIR)
    ground_truth = load_ground_truth(LABELS_PATH)
    labels_by_id = {row["call_id"]: row for row in ground_truth}
    splits_data = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))

    # 1. Standard 5-fold CV from splits.json (zero call-level leakage)
    standard_folds = [
        (fold["train_call_ids"], fold["val_call_ids"])
        for fold in splits_data["folds"].values()
    ]
    prof_oof, comp_oof = _run_cv_folds(conversations, labels_by_id, standard_folds)
    prof_std_metrics = evaluate_profanity_results(ground_truth, prof_oof)
    comp_std_metrics = evaluate_compliance_results(ground_truth, comp_oof)

    # 2. Template-grouped 5-fold CV (unseen conversation templates)
    template_groups = [compute_template_group(c) for c in conversations]
    call_ids = [c.call_id for c in conversations]
    strata = [
        f"{int(labels_by_id[cid]['agent_profanity'])}_{int(labels_by_id[cid]['customer_profanity'])}_{int(labels_by_id[cid]['compliance_violation'])}"
        for cid in call_ids
    ]
    tpl_sgkf = StratifiedGroupKFold(n_splits=5)
    tpl_folds = [
        ([call_ids[i] for i in tr_idx], [call_ids[i] for i in va_idx])
        for tr_idx, va_idx in tpl_sgkf.split(call_ids, strata, template_groups)
    ]
    prof_tpl_oof, comp_tpl_oof = _run_cv_folds(conversations, labels_by_id, tpl_folds)
    prof_tpl_metrics = evaluate_profanity_results(ground_truth, prof_tpl_oof)
    comp_tpl_metrics = evaluate_compliance_results(ground_truth, comp_tpl_oof)

    # 3. Fit final production models on all 100 calls
    final_prof = _fit_profanity_for_calls(conversations, labels_by_id)
    final_comp = _fit_compliance_for_calls(conversations, labels_by_id)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {"pipeline": final_prof.pipeline, "threshold": final_prof.threshold},
        DEFAULT_PROFANITY_MODEL_PATH,
    )
    joblib.dump(
        {
            "role_pipeline": final_comp.role_pipeline,
            "sequence_classifier": final_comp.sequence_classifier,
            "threshold": final_comp.threshold,
        },
        DEFAULT_COMPLIANCE_MODEL_PATH,
    )

    (MODELS_DIR / "oof_profanity.json").write_text(
        json.dumps([r.model_dump() for r in prof_oof], indent=2),
        encoding="utf-8",
    )
    (MODELS_DIR / "oof_compliance.json").write_text(
        json.dumps([r.model_dump() for r in comp_oof], indent=2),
        encoding="utf-8",
    )

    tpl_report = {
        "evaluation_type": "template_grouped_5fold_cv",
        "num_unique_templates": len(set(template_groups)),
        "profanity": prof_tpl_metrics,
        "compliance": comp_tpl_metrics,
    }
    (RESULTS_DIR / "ml_template_cv_metrics.json").write_text(
        json.dumps(tpl_report, indent=2),
        encoding="utf-8",
    )

    print("=== ML Training & CV Summary ===")
    print(
        f"[Standard 5-Fold OOF | Profanity ] Acc={prof_std_metrics['overall']['accuracy']:.4f} "
        f"P={prof_std_metrics['overall']['precision']:.4f} R={prof_std_metrics['overall']['recall']:.4f} "
        f"F1={prof_std_metrics['overall']['f1']:.4f} "
        f"(Agent F1={prof_std_metrics['agent']['f1']:.4f}, Cust F1={prof_std_metrics['customer']['f1']:.4f})"
    )
    print(
        f"[Standard 5-Fold OOF | Compliance] Acc={comp_std_metrics['overall']['accuracy']:.4f} "
        f"P={comp_std_metrics['overall']['precision']:.4f} R={comp_std_metrics['overall']['recall']:.4f} "
        f"F1={comp_std_metrics['overall']['f1']:.4f}"
    )
    print(
        f"[Template-Grouped CV | Profanity ] Acc={prof_tpl_metrics['overall']['accuracy']:.4f} "
        f"P={prof_tpl_metrics['overall']['precision']:.4f} R={prof_tpl_metrics['overall']['recall']:.4f} "
        f"F1={prof_tpl_metrics['overall']['f1']:.4f} "
        f"(Agent F1={prof_tpl_metrics['agent']['f1']:.4f}, Cust F1={prof_tpl_metrics['customer']['f1']:.4f})"
    )
    print(
        f"[Template-Grouped CV | Compliance] Acc={comp_tpl_metrics['overall']['accuracy']:.4f} "
        f"P={comp_tpl_metrics['overall']['precision']:.4f} R={comp_tpl_metrics['overall']['recall']:.4f} "
        f"F1={comp_tpl_metrics['overall']['f1']:.4f}"
    )
    print(f"Saved models to {MODELS_DIR} and template-CV metrics to {RESULTS_DIR / 'ml_template_cv_metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
