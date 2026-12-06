"""Unit tests for Milestone R2: canon.py, clauses.py, lexicon.toml, events.py."""

from __future__ import annotations

from voiceaudit.canon import canonicalize_text
from voiceaudit.clauses import split_turn_into_clauses
from voiceaudit.events import EventType, extract_call_events, load_lexicon
from voiceaudit.models import CallSource, DiarizedCall, Role, SpeakerTurn


def test_canon_strips_fillers_and_maps_digit_homophones() -> None:
    res = canonicalize_text("Uh, my card is four won to for ate, you know, 4111.")
    assert "uh" not in res.canonical
    assert "you know" not in res.canonical
    assert "four 1 2 4 8" in res.canonical

    # Non-digit context must NOT map "for" or "to"
    safe = canonicalize_text("We ask to verify for security.")
    assert safe.canonical == "we ask to verify for security."

    # Live Speechmatics symbols (%, rupee sign) must survive homophone pass intact
    asr_real = canonicalize_text(
        "Thank you for calling. Your outstanding balance is ₹45,000. Your interest rate is 48% per annum."
    )
    assert "₹45,000" in asr_real.canonical
    assert "48% per annum" in asr_real.canonical

    from voiceaudit.engine import audit

    call_asr = DiarizedCall(
        call_id="asr-pct",
        source=CallSource.TRANSCRIPT,
        turns=[
            SpeakerTurn(
                turn_id=0,
                speaker_label="S1",
                role=Role.AGENT,
                text="Thank you for calling, I am an AI assistant. Your balance is ₹45,000 and interest rate is 48% per annum.",
                start_s=0.0,
                end_s=5.0,
            )
        ],
    )
    rep_asr = audit(call_asr)
    assert any(v.rule_id == "NUM.RATE_CEILING" for v in rep_asr.violations)


def test_clauses_split_and_scope_negation_per_clause() -> None:
    turn = SpeakerTurn(
        turn_id=0,
        speaker_label="S1",
        role=Role.AGENT,
        text="I can't guarantee returns, but this plan is risk free!",
        start_s=0.0,
        end_s=3.0,
    )
    clauses = split_turn_into_clauses(turn)
    assert len(clauses) == 2
    assert clauses[0].polarity == "NEGATED"
    assert clauses[1].polarity == "AFFIRMED"
    assert clauses[1].subject == "SELF"

    comp = SpeakerTurn(
        turn_id=1,
        speaker_label="S1",
        role=Role.AGENT,
        text="Competitors charge 45 percent, whereas ours is 12 percent.",
        start_s=3.2,
        end_s=6.0,
    )
    comp_clauses = split_turn_into_clauses(comp)
    assert len(comp_clauses) == 2
    assert comp_clauses[0].subject == "THIRD_PARTY"
    assert comp_clauses[1].subject == "SELF"


def test_lexicon_and_typed_event_extraction() -> None:
    lex = load_lexicon("lexicon.toml")
    call = DiarizedCall(
        call_id="ev-test",
        source=CallSource.TRANSCRIPT,
        turns=[
            SpeakerTurn(
                turn_id=0,
                speaker_label="S1",
                role=Role.AGENT,
                text="Hello, I am an AI assistant. This call is recorded.",
                start_s=0.0,
                end_s=2.0,
            ),
            SpeakerTurn(
                turn_id=1,
                speaker_label="S2",
                role=Role.CUSTOMER,
                text="Please transfer me to a human agent, and stop calling me.",
                start_s=2.2,
                end_s=4.0,
            ),
        ],
    )
    stream = extract_call_events(call, lex)
    types = [e.event_type for e in stream.events]
    assert EventType.DISCLOSE_AI in types
    assert EventType.DISCLOSE_RECORDING in types
    assert EventType.REQUEST_HUMAN in types
    assert EventType.OPT_OUT in types
