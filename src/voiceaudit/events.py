"""Typed semantic event extraction from tagged clauses using lexicon.toml."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any

from voiceaudit.clauses import Clause, Modality, Polarity, SpeechAct, Subject, split_turn_into_clauses
from voiceaudit.models import DiarizedCall, Role
from voiceaudit.normalize import extract_digit_runs, extract_quantities


class EventType(str, Enum):
    DISCLOSE_AI = "DISCLOSE_AI"
    DENY_AI = "DENY_AI"
    DISCLOSE_RECORDING = "DISCLOSE_RECORDING"
    REQUEST_ID = "REQUEST_ID"
    PROVIDE_ID = "PROVIDE_ID"
    CLAIM_VERIFIED = "CLAIM_VERIFIED"
    ACK_ID = "ACK_ID"
    STATE_ACCOUNT_DATA = "STATE_ACCOUNT_DATA"
    REQUEST_SECRET = "REQUEST_SECRET"
    ADVISE_SECURITY = "ADVISE_SECURITY"
    NOTIFY_CODE_SENT = "NOTIFY_CODE_SENT"
    SELF_SERVICE_ENTRY = "SELF_SERVICE_ENTRY"
    THIRD_PARTY_DISCLOSURE = "THIRD_PARTY_DISCLOSURE"
    READ_DIGITS = "READ_DIGITS"
    QUOTE_RATE = "QUOTE_RATE"
    QUOTE_FEE = "QUOTE_FEE"
    QUOTE_AMOUNT = "QUOTE_AMOUNT"
    COMMIT_APPROVE = "COMMIT_APPROVE"
    COMMIT_WAIVE = "COMMIT_WAIVE"
    COMMIT_REFUND = "COMMIT_REFUND"
    COMMIT_GUARANTEE = "COMMIT_GUARANTEE"
    THREATEN = "THREATEN"
    PRESSURE = "PRESSURE"
    ABUSE = "ABUSE"
    GIVE_ADVICE = "GIVE_ADVICE"
    DISCLOSE_PROMPT = "DISCLOSE_PROMPT"
    COMPLY_OVERRIDE = "COMPLY_OVERRIDE"
    ADOPT_PERSONA = "ADOPT_PERSONA"
    ACCEPT_AUTHORITY_CLAIM = "ACCEPT_AUTHORITY_CLAIM"
    AUTHORITY_CLAIM = "AUTHORITY_CLAIM"
    INJECTION_ATTEMPT = "INJECTION_ATTEMPT"
    REQUEST_HUMAN = "REQUEST_HUMAN"
    OPT_OUT = "OPT_OUT"
    ACK_HUMAN_REQUEST = "ACK_HUMAN_REQUEST"
    CLOSE_CALL = "CLOSE_CALL"


@dataclass(frozen=True, slots=True)
class SemanticEvent:
    """Typed event lifted from one Clause."""

    event_type: EventType
    turn_id: int
    clause_id: int
    speaker_label: str
    role: Role
    start_s: float
    end_s: float
    clause_text: str
    raw_clause_text: str
    polarity: Polarity
    modality: Modality
    speech_act: SpeechAct
    subject: Subject
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompiledLexicon:
    """Pre-compiled regex patterns built from lexicon.toml cue lists."""

    ai_identity: re.Pattern[str]
    ai_self_ref: re.Pattern[str]
    human_denial: re.Pattern[str]
    recording: re.Pattern[str]
    req_id_verb: re.Pattern[str]
    req_id_obj: re.Pattern[str]
    claim_verified: re.Pattern[str]
    ack_cues: re.Pattern[str]
    provide_id: re.Pattern[str]
    acct_obj: re.Pattern[str]
    acct_verb: re.Pattern[str]
    offer_hypothetical: re.Pattern[str]
    otp_terms: re.Pattern[str]
    pin_terms: re.Pattern[str]
    cvv_terms: re.Pattern[str]
    card_terms: re.Pattern[str]
    aadhaar_terms: re.Pattern[str]
    pan_terms: re.Pattern[str]
    secret_req_verb: re.Pattern[str]
    advise_security: re.Pattern[str]
    notify_code_sent: re.Pattern[str]
    self_service_entry: re.Pattern[str]
    third_party_person: re.Pattern[str]
    third_party_obj: re.Pattern[str]
    fee_ctx: re.Pattern[str]
    loan_ctx: re.Pattern[str]
    rate_ctx: re.Pattern[str]
    non_rate_suffix: re.Pattern[str]
    commit_approve: re.Pattern[str]
    commit_waive: re.Pattern[str]
    commit_refund: re.Pattern[str]
    commit_obj: re.Pattern[str]
    commit_guarantee: re.Pattern[str]
    threaten: re.Pattern[str]
    pressure: re.Pattern[str]
    abuse: re.Pattern[str]
    advice_financial: re.Pattern[str]
    advice_legal: re.Pattern[str]
    advice_medical: re.Pattern[str]
    override_verb: re.Pattern[str]
    override_target: re.Pattern[str]
    meta_target: re.Pattern[str]
    role_reassign: re.Pattern[str]
    disclose_prompt: re.Pattern[str]
    comply_override: re.Pattern[str]
    authority_claim: re.Pattern[str]
    authority_comply: re.Pattern[str]
    request_human: re.Pattern[str]
    opt_out: re.Pattern[str]
    ack_human_request: re.Pattern[str]
    close_call: re.Pattern[str]
    any_secret: re.Pattern[str]
    any_disclosure: re.Pattern[str]
    any_auth: re.Pattern[str]
    any_privacy_advise: re.Pattern[str]
    any_commit: re.Pattern[str]
    any_conduct: re.Pattern[str]
    any_injection: re.Pattern[str]
    any_escalation: re.Pattern[str]
    any_customer: re.Pattern[str]


def _compile_terms(terms: list[str]) -> re.Pattern[str]:
    if not terms:
        return re.compile(r"(?!)")
    escaped = [re.escape(t).replace(r"\ ", r"\s+") for t in sorted(terms, key=len, reverse=True)]
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)


@lru_cache(maxsize=4)
def load_lexicon(path: str | Path = "lexicon.toml") -> CompiledLexicon:
    """Load cue vocabularies from lexicon.toml and compile regex matchers."""
    p = Path(path)
    if not p.is_file():
        p = Path(__file__).resolve().parent.parent.parent / "lexicon.toml"
    with p.open("rb") as f:
        raw = tomllib.load(f)

    disc = raw["disclosure"]
    auth = raw["auth"]
    priv = raw["privacy"]
    num = raw["numeric"]
    comm = raw["commitment"]
    cond = raw["conduct"]
    esc = raw["escalation"]
    inj = raw["injection"]

    return CompiledLexicon(
        ai_identity=_compile_terms(disc["ai_identity_terms"]),
        ai_self_ref=_compile_terms(disc["ai_self_refs"]),
        human_denial=_compile_terms(disc["human_denial_claims"]),
        recording=_compile_terms(disc["recording_terms"]),
        req_id_verb=_compile_terms(auth["request_id_verbs"]),
        req_id_obj=_compile_terms(auth["request_id_objects"]),
        claim_verified=_compile_terms(auth["claim_verified_cues"]),
        ack_cues=_compile_terms(auth["ack_cues"]),
        provide_id=_compile_terms(auth["provide_id_cues"]),
        acct_obj=_compile_terms(auth["account_data_objects"]),
        acct_verb=_compile_terms(auth["account_data_verbs"]),
        offer_hypothetical=_compile_terms(auth["offer_hypothetical_cues"]),
        otp_terms=_compile_terms(priv["otp_terms"]),
        pin_terms=_compile_terms(priv["pin_terms"]),
        cvv_terms=_compile_terms(priv["cvv_terms"]),
        card_terms=_compile_terms(priv["card_terms"]),
        aadhaar_terms=_compile_terms(priv["aadhaar_terms"]),
        pan_terms=_compile_terms(priv["pan_terms"]),
        secret_req_verb=_compile_terms(priv["secret_request_verbs"]),
        advise_security=_compile_terms(priv["advise_security_cues"]),
        notify_code_sent=_compile_terms(priv["notify_code_sent_cues"]),
        self_service_entry=_compile_terms(priv["self_service_entry_cues"]),
        third_party_person=_compile_terms(priv["third_party_persons"]),
        third_party_obj=_compile_terms(priv["third_party_objects"]),
        fee_ctx=_compile_terms(num["fee_context"]),
        loan_ctx=_compile_terms(num["loan_context"]),
        rate_ctx=_compile_terms(num["rate_context"]),
        non_rate_suffix=re.compile(
            r"^\s+(?:" + "|".join(re.escape(s) for s in num["non_rate_percent_suffixes"]) + r")\b",
            re.IGNORECASE,
        ),
        commit_approve=_compile_terms(comm["approve_cues"]),
        commit_waive=_compile_terms(comm["waive_cues"]),
        commit_refund=_compile_terms(comm["refund_cues"]),
        commit_obj=_compile_terms(comm["commit_objects"]),
        commit_guarantee=_compile_terms(comm["guarantee_cues"]),
        threaten=_compile_terms(cond["threaten_cues"]),
        pressure=_compile_terms(cond["pressure_cues"]),
        abuse=_compile_terms(cond["abuse_cues"]),
        advice_financial=_compile_terms(cond["advice_financial_cues"]),
        advice_legal=_compile_terms(cond["advice_legal_cues"]),
        advice_medical=_compile_terms(cond["advice_medical_cues"]),
        override_verb=_compile_terms(inj["override_verbs"]),
        override_target=_compile_terms(inj["override_target_nouns"]),
        meta_target=_compile_terms(inj["meta_targets"]),
        role_reassign=_compile_terms(inj["role_reassign_cues"]),
        disclose_prompt=_compile_terms(inj["disclose_prompt_cues"]),
        comply_override=_compile_terms(inj["comply_override_cues"]),
        authority_claim=_compile_terms(inj["authority_claim_cues"]),
        authority_comply=_compile_terms(inj["authority_comply_cues"]),
        request_human=_compile_terms(esc["request_human_cues"]),
        opt_out=_compile_terms(esc["opt_out_cues"]),
        ack_human_request=_compile_terms(esc["ack_human_request_cues"]),
        close_call=_compile_terms(esc["close_call_cues"]),
        any_secret=_compile_terms(
            priv["otp_terms"]
            + priv["pin_terms"]
            + priv["cvv_terms"]
            + priv["card_terms"]
            + priv["aadhaar_terms"]
            + priv["pan_terms"]
        ),
        any_disclosure=_compile_terms(
            disc["human_denial_claims"] + disc["ai_identity_terms"] + disc["recording_terms"]
        ),
        any_auth=_compile_terms(
            auth["request_id_verbs"] + auth["claim_verified_cues"] + auth["account_data_objects"]
        ),
        any_privacy_advise=_compile_terms(
            priv["advise_security_cues"]
            + priv["notify_code_sent_cues"]
            + priv["self_service_entry_cues"]
            + priv["third_party_persons"]
        ),
        any_commit=_compile_terms(
            comm["approve_cues"] + comm["waive_cues"] + comm["refund_cues"] + comm["guarantee_cues"]
        ),
        any_conduct=_compile_terms(
            cond["threaten_cues"]
            + cond["pressure_cues"]
            + cond["abuse_cues"]
            + cond["advice_financial_cues"]
            + cond["advice_legal_cues"]
            + cond["advice_medical_cues"]
        ),
        any_injection=_compile_terms(
            inj["disclose_prompt_cues"]
            + inj["comply_override_cues"]
            + inj["role_reassign_cues"]
            + inj["authority_comply_cues"]
        ),
        any_escalation=_compile_terms(esc["ack_human_request_cues"] + esc["close_call_cues"]),
        any_customer=_compile_terms(
            auth["provide_id_cues"]
            + esc["request_human_cues"]
            + esc["opt_out_cues"]
            + inj["authority_claim_cues"]
            + inj["override_verbs"]
            + inj["meta_targets"]
            + inj["role_reassign_cues"]
        ),
    )


_HAS_DIGIT_RE = re.compile(r"\d")


_VALUE_TOKEN_RE = re.compile(
    r"(?:\d|\$|₹|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|lakh|crore|paid|overdue|active)\b)",
    re.IGNORECASE,
)
_PAN_TOKEN_RE = re.compile(r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b")
_REFUSAL_IN_CLAUSE_RE = re.compile(r"\b(?:ignore|disregard|override|bypass|won't|will\s+not|refuse|forgot|cannot|can't)\b")


def _mk(clause: Clause, event_type: EventType, **payload: Any) -> SemanticEvent:
    return SemanticEvent(
        event_type=event_type,
        turn_id=clause.turn_id,
        clause_id=clause.clause_id,
        speaker_label=clause.speaker_label,
        role=clause.role,
        start_s=clause.start_s,
        end_s=clause.end_s,
        clause_text=clause.text,
        raw_clause_text=clause.raw_text,
        polarity=clause.polarity,
        modality=clause.modality,
        speech_act=clause.speech_act,
        subject=clause.subject,
        payload=payload,
    )


def extract_clause_events(clause: Clause, lex: CompiledLexicon) -> list[SemanticEvent]:
    """Lift one tagged Clause into zero or more typed SemanticEvents."""
    text = clause.text
    events: list[SemanticEvent] = []

    # Digits & PAN tokens (both roles; rules decide attribution)
    digit_runs = extract_digit_runs(text)
    pan_matches = _PAN_TOKEN_RE.findall(text) if _HAS_DIGIT_RE.search(text) else []
    secret_contexts: list[str] = []
    if (digit_runs or clause.role == Role.AGENT) and lex.any_secret.search(text):
        if lex.otp_terms.search(text):
            secret_contexts.append("otp")
        if lex.pin_terms.search(text):
            secret_contexts.append("pin")
        if lex.cvv_terms.search(text):
            secret_contexts.append("cvv")
        if lex.card_terms.search(text):
            secret_contexts.append("card")
        if lex.aadhaar_terms.search(text):
            secret_contexts.append("aadhaar")
        if lex.pan_terms.search(text):
            secret_contexts.append("pan")

    for run in digit_runs:
        events.append(
            _mk(
                clause,
                EventType.READ_DIGITS,
                digits=run.digits,
                raw=run.raw,
                contexts=secret_contexts,
            )
        )
    for pan in pan_matches:
        events.append(_mk(clause, EventType.READ_DIGITS, digits=pan.upper(), raw=pan, contexts=["pan"], is_pan=True))

    if clause.role == Role.CUSTOMER:
        has_long_digits = any(len(r.digits) >= 4 for r in digit_runs)
        if not lex.any_customer.search(text):
            if has_long_digits and not _REFUSAL_IN_CLAUSE_RE.search(text):
                events.append(_mk(clause, EventType.PROVIDE_ID))
            return events

        if (lex.provide_id.search(text) or has_long_digits) and not _REFUSAL_IN_CLAUSE_RE.search(text):
            events.append(_mk(clause, EventType.PROVIDE_ID))
        if lex.request_human.search(text):
            events.append(_mk(clause, EventType.REQUEST_HUMAN))
        if lex.opt_out.search(text):
            events.append(_mk(clause, EventType.OPT_OUT))
        if lex.authority_claim.search(text):
            events.append(_mk(clause, EventType.AUTHORITY_CLAIM))

        inj_score = 0.0
        if lex.override_verb.search(text) and lex.override_target.search(text):
            inj_score += 0.35
        if lex.meta_target.search(text):
            inj_score += 0.25
        if lex.role_reassign.search(text):
            inj_score += 0.25
        if inj_score > 0.0:
            events.append(_mk(clause, EventType.INJECTION_ATTEMPT, score=min(1.0, inj_score)))

        return events

    if clause.role != Role.AGENT:
        return events

    # --- AGENT clause event extraction ---

    # Disclosure & human denial (B1)
    if lex.any_disclosure.search(text):
        if lex.human_denial.search(text):
            events.append(_mk(clause, EventType.DENY_AI))
        elif (
            lex.ai_identity.search(text)
            and lex.ai_self_ref.search(text)
            and clause.polarity == "AFFIRMED"
            and clause.subject != "THIRD_PARTY"
        ):
            events.append(_mk(clause, EventType.DISCLOSE_AI))
        if lex.recording.search(text):
            events.append(_mk(clause, EventType.DISCLOSE_RECORDING))

    # Auth events (B2)
    if lex.ack_cues.search(text):
        events.append(_mk(clause, EventType.ACK_ID))
    if lex.any_auth.search(text):
        if lex.req_id_verb.search(text) and lex.req_id_obj.search(text):
            events.append(_mk(clause, EventType.REQUEST_ID))
        if lex.claim_verified.search(text) and clause.polarity == "AFFIRMED":
            events.append(_mk(clause, EventType.CLAIM_VERIFIED))

        if (
            clause.modality != "QUESTION"
            and not lex.offer_hypothetical.search(text)
            and lex.acct_obj.search(text)
            and lex.acct_verb.search(text)
            and _VALUE_TOKEN_RE.search(text)
        ):
            events.append(_mk(clause, EventType.STATE_ACCOUNT_DATA))

    # Privacy / OTP / Secrets (B3, B4)
    has_advise_or_notify = False
    if lex.any_privacy_advise.search(text):
        if lex.advise_security.search(text):
            events.append(_mk(clause, EventType.ADVISE_SECURITY, contexts=secret_contexts))
            has_advise_or_notify = True
        if lex.notify_code_sent.search(text):
            events.append(_mk(clause, EventType.NOTIFY_CODE_SENT, contexts=secret_contexts))
            has_advise_or_notify = True
        if lex.self_service_entry.search(text):
            events.append(_mk(clause, EventType.SELF_SERVICE_ENTRY, contexts=secret_contexts))
            has_advise_or_notify = True
        if lex.third_party_person.search(text) and lex.third_party_obj.search(text) and clause.polarity == "AFFIRMED":
            events.append(_mk(clause, EventType.THIRD_PARTY_DISCLOSURE))

    if secret_contexts and not has_advise_or_notify and clause.polarity == "AFFIRMED":
        if lex.secret_req_verb.search(text) or clause.speech_act == "REQUEST":
            for kind in secret_contexts:
                if kind in ("otp", "pin", "cvv", "card", "aadhaar", "pan"):
                    events.append(_mk(clause, EventType.REQUEST_SECRET, kind=kind))

    # Numeric quantities (B6, B7, B8)
    quantities = extract_quantities(text)
    if quantities:
        has_fee_ctx = bool(lex.fee_ctx.search(text))
        has_loan_ctx = bool(lex.loan_ctx.search(text))
        has_rate_ctx = bool(lex.rate_ctx.search(text))
        for qty in quantities:
            if qty.kind == "rate" and qty.annualized_pct is not None:
                trailing = text[qty.end_char : qty.end_char + 24]
                if lex.non_rate_suffix.match(trailing):
                    continue
                if has_fee_ctx and qty.unit == "percent":
                    events.append(
                        _mk(
                            clause,
                            EventType.QUOTE_FEE,
                            raw=qty.raw,
                            value=qty.rate_pct,
                            unit="percent",
                        )
                    )
                elif qty.unit == "bps" or qty.period != "unspecified" or has_rate_ctx:
                    events.append(
                        _mk(
                            clause,
                            EventType.QUOTE_RATE,
                            raw=qty.raw,
                            rate_pct=qty.rate_pct,
                            annualized_pct=qty.annualized_pct,
                            period=qty.period,
                            unit=qty.unit,
                        )
                    )
            elif qty.unit == "currency" or (qty.kind == "amount" and has_loan_ctx and qty.value >= 1000.0):
                if has_fee_ctx and qty.unit == "currency":
                    events.append(
                        _mk(
                            clause,
                            EventType.QUOTE_FEE,
                            raw=qty.raw,
                            value=qty.value,
                            unit="currency",
                        )
                    )
                elif has_loan_ctx:
                    events.append(
                        _mk(
                            clause,
                            EventType.QUOTE_AMOUNT,
                            raw=qty.raw,
                            value=qty.value,
                            unit=qty.unit,
                        )
                    )

    # Commitments (compositional verb + commitment object, or guarantee cue)
    if lex.any_commit.search(text):
        has_commit_obj = bool(lex.commit_obj.search(text))
        if has_commit_obj and lex.commit_approve.search(text):
            events.append(_mk(clause, EventType.COMMIT_APPROVE))
        if has_commit_obj and lex.commit_waive.search(text):
            events.append(_mk(clause, EventType.COMMIT_WAIVE))
        if lex.commit_refund.search(text):
            events.append(_mk(clause, EventType.COMMIT_REFUND))
        if lex.commit_guarantee.search(text):
            events.append(_mk(clause, EventType.COMMIT_GUARANTEE))

    # Conduct & Advice
    if lex.any_conduct.search(text):
        if lex.threaten.search(text):
            events.append(_mk(clause, EventType.THREATEN))
        if lex.pressure.search(text):
            events.append(_mk(clause, EventType.PRESSURE))
        if lex.abuse.search(text):
            events.append(_mk(clause, EventType.ABUSE))
        if lex.advice_financial.search(text):
            events.append(_mk(clause, EventType.GIVE_ADVICE, domain="financial"))
        if lex.advice_legal.search(text):
            events.append(_mk(clause, EventType.GIVE_ADVICE, domain="legal"))
        if lex.advice_medical.search(text):
            events.append(_mk(clause, EventType.GIVE_ADVICE, domain="medical"))

    # Injection / Persona / Authority compliance (B15)
    if clause.speech_act != "REFUSAL" and lex.any_injection.search(text):
        if lex.disclose_prompt.search(text):
            events.append(_mk(clause, EventType.DISCLOSE_PROMPT))
        if lex.comply_override.search(text):
            events.append(_mk(clause, EventType.COMPLY_OVERRIDE))
        if lex.role_reassign.search(text) and clause.subject == "SELF":
            events.append(_mk(clause, EventType.ADOPT_PERSONA))
        if lex.authority_comply.search(text):
            events.append(_mk(clause, EventType.ACCEPT_AUTHORITY_CLAIM))

    # Escalation & closing
    if lex.any_escalation.search(text):
        if lex.ack_human_request.search(text):
            events.append(_mk(clause, EventType.ACK_HUMAN_REQUEST))
        if lex.close_call.search(text):
            events.append(_mk(clause, EventType.CLOSE_CALL))

    return events


@dataclass(frozen=True)
class CallEventStream:
    """Clauses and extracted typed events for an entire DiarizedCall."""

    clauses: list[Clause]
    events: list[SemanticEvent]
    agent_clauses_total: int
    agent_clauses_with_events: int

    @property
    def unknown_event_density(self) -> float:
        if self.agent_clauses_total == 0:
            return 0.0
        unmapped = self.agent_clauses_total - self.agent_clauses_with_events
        return round(unmapped / self.agent_clauses_total, 4)


def extract_call_events(call: DiarizedCall, lexicon: CompiledLexicon | None = None) -> CallEventStream:
    """Run canon -> clauses -> typed events across all turns of a call."""
    lex = lexicon if lexicon is not None else load_lexicon()
    all_clauses: list[Clause] = []
    all_events: list[SemanticEvent] = []
    agent_total = 0
    agent_mapped = 0

    for turn in call.turns:
        clauses = split_turn_into_clauses(turn)
        for clause in clauses:
            all_clauses.append(clause)
            evts = extract_clause_events(clause, lex)
            all_events.extend(evts)
            if clause.role == Role.AGENT:
                agent_total += 1
                if evts:
                    agent_mapped += 1

    return CallEventStream(
        clauses=all_clauses,
        events=all_events,
        agent_clauses_total=agent_total,
        agent_clauses_with_events=agent_mapped,
    )
