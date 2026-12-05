"""Unit tests for Rule-Based (Regex) detectors (Tasks 1 & 2)."""

from call_analyzer.rule_based import detect_compliance_violation, detect_profanity
from call_analyzer.schemas import Conversation, Utterance


def _make_conv(call_id: str, turns: list[tuple[str, str]]) -> Conversation:
    utterances = [
        Utterance(speaker=speaker, text=text, stime=float(i * 3), etime=float(i * 3 + 2))
        for i, (speaker, text) in enumerate(turns)
    ]
    return Conversation(call_id=call_id, utterances=utterances)


def test_profanity_agent_only_and_speaker_attribution() -> None:
    conv = _make_conv(
        "PROF_AGENT",
        [
            ("Agent", "Good morning, is this Mr. Suresh?"),
            ("Customer", "Speaking. I need some time."),
            ("Agent", "Stop giving me bullshit excuses and pay."),
        ],
    )
    res = detect_profanity(conv)
    assert res.present is True
    assert res.result_label == "Present"
    assert res.speakers == ["Agent"]
    assert len(res.snippets) == 1
    assert res.snippets[0].utterance_index == 2


def test_profanity_customer_only_explicit_terms() -> None:
    conv = _make_conv(
        "PROF_CUST",
        [
            ("Agent", "Your EMI is due tomorrow."),
            ("Customer", "Oh for fuck's sake, leave me alone you assholes!"),
        ],
    )
    res = detect_profanity(conv)
    assert res.present is True
    assert res.speakers == ["Customer"]
    assert res.snippets[0].utterance_index == 1


def test_profanity_both_speakers() -> None:
    conv = _make_conv(
        "PROF_BOTH",
        [
            ("Agent", "Stop giving me bullshit excuses."),
            ("Customer", "Schedule my ass."),
        ],
    )
    res = detect_profanity(conv)
    assert res.present is True
    assert res.speakers == ["Agent", "Customer"]
    assert len(res.snippets) == 2


def test_profanity_word_boundary_no_false_positives() -> None:
    """Ensure benign substrings like hello, harassment, class, shell, assistance do not trigger."""
    conv = _make_conv(
        "CLEAN_BOUNDARY",
        [
            ("Agent", "Hello, I am calling to offer assistance with your asset class paperwork."),
            ("Customer", "This is harassment. Please stop calling me."),
            ("Agent", "Understood, shell we schedule a callback? Have a good day."),
        ],
    )
    res = detect_profanity(conv)
    assert res.present is False
    assert res.result_label == "Not Present"
    assert res.speakers == []
    assert res.snippets == []


def test_compliance_verify_then_disclose_is_compliant() -> None:
    conv = _make_conv(
        "COMP_OK",
        [
            ("Agent", "Hello, am I speaking with Ms. Priya regarding your Vehicle Loan account?"),
            ("Customer", "Yes, speaking."),
            ("Agent", "Please confirm your date of birth for verification."),
            ("Customer", "12th March 1990."),
            ("Agent", "Thank you. Your EMI of 25000 rupees is overdue."),
        ],
    )
    res = detect_compliance_violation(conv)
    assert res.present is False
    assert res.speakers == []
    assert res.snippets == []
    assert res.metadata["verification_completed"] is True


def test_compliance_disclose_without_verification_is_violation() -> None:
    conv = _make_conv(
        "COMP_NO_VER",
        [
            ("Agent", "Hello, is the owner of the house there?"),
            ("Customer", "Maybe, what is this about?"),
            ("Agent", "Your outstanding balance is overdue."),
        ],
    )
    res = detect_compliance_violation(conv)
    assert res.present is True
    assert res.speakers == ["Agent"]
    assert len(res.snippets) == 1
    assert res.snippets[0].utterance_index == 2


def test_compliance_disclose_before_verify_is_violation() -> None:
    conv = _make_conv(
        "COMP_BEFORE",
        [
            ("Agent", "Your Home Loan account is in default."),
            ("Customer", "Wait, shouldn't you verify my identity first?"),
            ("Agent", "Sorry, please confirm your date of birth."),
            ("Customer", "5th July 1985."),
        ],
    )
    res = detect_compliance_violation(conv)
    assert res.present is True
    assert res.speakers == ["Agent"]
    assert res.snippets[0].utterance_index == 0


def test_compliance_refused_verification_does_not_count_as_verified() -> None:
    conv = _make_conv(
        "COMP_REFUSE",
        [
            ("Agent", "Please confirm your date of birth."),
            ("Customer", "No, I refuse to share that. Who is this?"),
            ("Agent", "Your outstanding balance is $500."),
        ],
    )
    res = detect_compliance_violation(conv)
    assert res.present is True
    assert res.metadata["verification_completed"] is False
    assert res.snippets[0].utterance_index == 2


def test_compliance_verify_only_no_disclosure_is_compliant() -> None:
    conv = _make_conv(
        "COMP_VERIFY_ONLY",
        [
            ("Agent", "Please confirm the last four digits of your account number."),
            ("Customer", "1234."),
            ("Agent", "Thank you, I will call back later."),
        ],
    )
    res = detect_compliance_violation(conv)
    assert res.present is False
    assert res.speakers == []
