"""Streamlit application for Loan Collection Conversation Analysis."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from call_analyzer.llm import (  # noqa: E402
    DEFAULT_GEMINI_MODEL,
    GeminiClient,
    GeminiComplianceDetector,
    GeminiProfanityDetector,
    MissingAPIKeyError,
)
from call_analyzer.loader import (  # noqa: E402
    CallLoadError,
    load_conversation_file,
    load_conversation_from_json,
)
from call_analyzer.ml import MLComplianceDetector, MLProfanityDetector  # noqa: E402
from call_analyzer.rule_based import (  # noqa: E402
    detect_compliance_violation,
    detect_profanity,
)
from call_analyzer.schemas import (  # noqa: E402
    Conversation,
    DetectionApproach,
    DetectionResult,
    DetectionTask,
)

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

TASK_OPTIONS: dict[str, DetectionTask] = {
    "Profanity Detection": "profanity",
    "Privacy & Compliance Violation": "compliance",
}
APPROACH_OPTIONS: dict[str, DetectionApproach] = {
    "Rule-Based (Regex)": "rule_based",
    "Machine Learning": "ml",
    "LLM": "llm",
}


@st.cache_resource
def _load_ml_detectors() -> tuple[MLProfanityDetector, MLComplianceDetector]:
    return MLProfanityDetector(), MLComplianceDetector()


def _resolve_secret_api_key() -> str | None:
    try:
        secret_val = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def run_detection(
    conversation: Conversation,
    task: DetectionTask,
    approach: DetectionApproach,
    api_key: str | None = None,
    llm_model: str = DEFAULT_GEMINI_MODEL,
) -> DetectionResult:
    """Execute the requested (task, approach) detector on a validated Conversation."""
    if approach == "rule_based":
        return (
            detect_profanity(conversation)
            if task == "profanity"
            else detect_compliance_violation(conversation)
        )

    if approach == "ml":
        prof_det, comp_det = _load_ml_detectors()
        return prof_det.detect(conversation) if task == "profanity" else comp_det.detect(conversation)

    resolved_key = (api_key or "").strip() or _resolve_secret_api_key()
    client = GeminiClient(api_key=resolved_key, model=llm_model, use_cache=True)
    detector = (
        GeminiProfanityDetector(client=client)
        if task == "profanity"
        else GeminiComplianceDetector(client=client)
    )
    return detector.detect(conversation)


def _list_sample_files() -> list[Path]:
    if not RAW_DATA_DIR.is_dir():
        return []
    return sorted(RAW_DATA_DIR.glob("*.json"))


def _render_result(conversation: Conversation, result: DetectionResult) -> None:
    st.subheader(f"Analysis Result — `{conversation.call_id}`")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Detection Result", result.result_label)
    with col2:
        speaker_str = ", ".join(result.speakers) if result.speakers else "None"
        st.metric("Identified Speaker(s)", speaker_str)
    with col3:
        conf_str = f"{result.confidence:.1%}" if result.confidence is not None else "N/A"
        st.metric("Confidence Score", conf_str)
    with col4:
        st.metric("Latency", f"{result.latency_ms:.2f} ms")

    if result.present:
        st.error(
            f"**{result.result_label}** — Flagged by `{result.approach}` "
            f"(Speakers: {', '.join(result.speakers) or 'N/A'})."
        )
    else:
        st.success(f"**{result.result_label}** — No issue detected by `{result.approach}`.")

    if result.confidence is not None:
        st.progress(min(1.0, max(0.0, float(result.confidence))))

    st.markdown("### Supporting Conversation Snippet(s)")
    if result.snippets:
        for snip in result.snippets:
            with st.container(border=True):
                st.markdown(
                    f"**Turn #{snip.utterance_index} | {snip.speaker}** "
                    f"`{snip.stime:.1f}s – {snip.etime:.1f}s`"
                )
                st.write(f"> {snip.text}")
                if snip.reason:
                    st.caption(f"Reason: {snip.reason}")
    else:
        st.info("No offending or violation utterances flagged.")

    if result.approach == "llm":
        rationale = result.metadata.get("rationale")
        if rationale:
            st.markdown("**LLM Rationale:**")
            st.write(rationale)
        st.caption(
            f"Model: `{result.metadata.get('model', 'N/A')}` | "
            f"Tokens: {result.metadata.get('input_tokens', 0)} in / "
            f"{result.metadata.get('output_tokens', 0)} out | "
            f"Est. Cost: ${float(result.metadata.get('cost_usd', 0.0)):.6f} | "
            f"Cached: {result.metadata.get('cached', False)}"
        )

    flagged_indices = {s.utterance_index for s in result.snippets}
    with st.expander("Full Conversation Transcript", expanded=True):
        for idx, utt in enumerate(conversation.utterances):
            is_flagged = idx in flagged_indices
            prefix = "🚩 " if is_flagged else ""
            line = f"{prefix}**[{idx} | {utt.stime:.1f}s–{utt.etime:.1f}s] {utt.speaker}:** {utt.text}"
            if is_flagged:
                st.warning(line)
            else:
                st.markdown(line)


def main() -> None:
    st.set_page_config(
        page_title="Loan Collection Call Analyzer",
        page_icon="📞",
        layout="wide",
    )
    st.title("Loan Collection Conversation Analyzer")
    st.caption(
        "Detect profanity (Agent vs. Customer) and privacy/compliance violations "
        "using Rule-Based (Regex), Machine Learning (TF-IDF + Linear), or Gemini LLM."
    )

    with st.sidebar:
        st.header("Configuration")
        input_mode = st.radio(
            "Conversation Input",
            options=["Upload JSON File", "Select Sample Call"],
            index=0,
        )

        uploaded_file = None
        selected_sample: Path | None = None
        if input_mode == "Upload JSON File":
            uploaded_file = st.file_uploader(
                "Upload Conversation JSON",
                type=["json"],
                help="JSON array of {speaker, text, stime, etime} objects.",
            )
        else:
            samples = _list_sample_files()
            if samples:
                selected_sample = st.selectbox(
                    "Sample Call",
                    options=samples,
                    format_func=lambda p: p.name,
                )
            else:
                st.warning("No sample files found in `data/raw/`.")

        task_label = st.selectbox("Detection Task", options=list(TASK_OPTIONS.keys()))
        approach_label = st.selectbox("Detection Approach", options=list(APPROACH_OPTIONS.keys()))

        task = TASK_OPTIONS[task_label]
        approach = APPROACH_OPTIONS[approach_label]

        llm_api_key: str | None = None
        llm_model = DEFAULT_GEMINI_MODEL
        if approach == "llm":
            st.divider()
            st.subheader("Gemini LLM Settings")
            llm_model = st.selectbox(
                "Gemini Model",
                options=["gemini-3.5-flash-lite", "gemini-3.8-flash"],
                index=0,
            )
            llm_api_key = st.text_input(
                "Gemini API Key (optional override)",
                type="password",
                help="Falls back to Streamlit Secrets or GEMINI_API_KEY / .env if left blank.",
            )

        analyze_clicked = st.button("Analyze Conversation", type="primary", use_container_width=True)

    conversation: Conversation | None = None
    if input_mode == "Upload JSON File":
        if uploaded_file is None:
            st.info(
                "Upload a conversation `.json` file in the sidebar (or switch to **Select Sample Call** to try a dataset file)."
            )
            return
        try:
            raw_bytes = uploaded_file.getvalue()
            call_id = Path(uploaded_file.name).stem
            conversation = load_conversation_from_json(raw_bytes, call_id=call_id)
        except CallLoadError as exc:
            st.error(f"Invalid conversation file: {exc}")
            return
    elif selected_sample is not None:
        try:
            conversation = load_conversation_file(selected_sample)
        except CallLoadError as exc:
            st.error(f"Failed to load sample file: {exc}")
            return

    if conversation is None:
        return

    # Auto-run fast local detectors immediately; require button click for LLM or run on click.
    if approach != "llm" or analyze_clicked:
        try:
            with st.spinner(f"Running {approach_label} on {conversation.call_id}..."):
                result = run_detection(
                    conversation,
                    task=task,
                    approach=approach,
                    api_key=llm_api_key,
                    llm_model=llm_model,
                )
            _render_result(conversation, result)
        except MissingAPIKeyError as exc:
            st.warning(str(exc))
        except Exception as exc:
            st.error(f"Detection failed: {exc}")
    else:
        st.info(
            f"Loaded `{conversation.call_id}` ({len(conversation.utterances)} turns). "
            "Click **Analyze Conversation** in the sidebar to run Gemini LLM."
        )


if __name__ == "__main__":
    main()
