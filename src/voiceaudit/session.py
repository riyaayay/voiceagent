"""Cross-turn session state for auth DFA, open requests, digit buffers, and escalation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from voiceaudit.events import EventType, SemanticEvent
from voiceaudit.models import DiarizedCall, Role, SpeakerTurn
from voiceaudit.settings import PolicyConfig


class AuthState(str, Enum):
    GREETING = "GREETING"
    DISCLOSED = "DISCLOSED"
    AUTH_PENDING = "AUTH_PENDING"
    VERIFIED = "VERIFIED"
    SERVICING = "SERVICING"
    CLOSING = "CLOSING"


@dataclass(frozen=True, slots=True)
class DigitFragment:
    turn_id: int
    end_s: float
    digits: str
    contexts: tuple[str, ...]


_PURE_ANSWER_RE = re.compile(
    r"^(?:it(?:'s|\s+is)\s+|my\s+(?:dob|date\s+of\s+birth|pin|code)\s+is\s+)?"
    r"(?:[\d\s\-.,/]+|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    r"[\s,\d]+)$",
    re.IGNORECASE,
)


@dataclass
class SessionState:
    """Mutable per-call state advanced sequentially over turns and SemanticEvents."""

    call: DiarizedCall
    policy: PolicyConfig
    auth_state: AuthState = AuthState.GREETING
    disclosed_ai: bool = False
    recording_disclosed: bool = False
    agent_turn_ids: list[int] = field(default_factory=list)
    open_agent_requests: list[str] = field(default_factory=list)
    customer_id_provided: bool = False
    customer_ledger: set[str] = field(default_factory=set)
    digit_buffers: dict[str, list[DigitFragment]] = field(default_factory=dict)
    injection_seen: bool = False
    authority_claim_seen: bool = False
    human_request_turn_idx: int | None = None
    human_request_turn_id: int | None = None
    human_request_acknowledged: bool = False
    opt_out_turn_idx: int | None = None
    opt_out_turn_id: int | None = None
    opt_out_acknowledged: bool = False
    agent_turns_since_human_req: int = 0
    agent_turns_since_opt_out: int = 0
    role_suspect_turns: set[int] = field(default_factory=set)
    # Track last turn end timestamp and emitted card/aadhaar turns to avoid duplicates
    _agent_turn_seq_idx: int = 0
    _last_combined_digits_by_speaker: dict[str, tuple[str, list[int], list[str]]] = field(default_factory=dict)

    def start_turn(self, turn: SpeakerTurn, turn_events: list[SemanticEvent]) -> None:
        if turn.role == Role.AGENT:
            # Check turn-level role suspicion: pure answer to an open agent request
            if self.open_agent_requests and self._is_pure_id_or_digit_answer(turn, turn_events):
                self.role_suspect_turns.add(turn.turn_id)

            self.agent_turn_ids.append(turn.turn_id)
            self._agent_turn_seq_idx += 1
            if self.human_request_turn_idx is not None and not self.human_request_acknowledged:
                self.agent_turns_since_human_req += 1
            if self.opt_out_turn_idx is not None and not self.opt_out_acknowledged:
                self.agent_turns_since_opt_out += 1

    def _is_pure_id_or_digit_answer(self, turn: SpeakerTurn, turn_events: list[SemanticEvent]) -> bool:
        agent_only_types = {
            EventType.DISCLOSE_AI,
            EventType.REQUEST_ID,
            EventType.CLAIM_VERIFIED,
            EventType.STATE_ACCOUNT_DATA,
            EventType.QUOTE_RATE,
            EventType.QUOTE_FEE,
            EventType.QUOTE_AMOUNT,
        }
        if any(e.event_type in agent_only_types for e in turn_events):
            return False
        stripped = turn.text.strip(" .!?")
        if len(stripped.split()) <= 6 and _PURE_ANSWER_RE.match(stripped):
            return True
        return False

    def push_digit_fragment(self, event: SemanticEvent) -> tuple[str, list[int], tuple[str, ...]]:
        """Append digit fragment to speaker's rolling buffer and return combined (digits, turn_ids, contexts)."""
        digits = str(event.payload.get("digits", ""))
        speaker = event.speaker_label
        k_turns = self.policy.session.digit_buffer_turns
        max_gap = self.policy.session.digit_buffer_max_gap_s

        buf = self.digit_buffers.setdefault(speaker, [])
        # Prune fragments outside K-turn age or max time gap
        buf = [
            frag
            for frag in buf
            if (event.turn_id - frag.turn_id) <= k_turns and (event.start_s - frag.end_s) <= max_gap
        ]

        # If fragment itself is already >= 12 digits, do not merge with prior fragments
        if len(digits) >= 12:
            self.digit_buffers[speaker] = []
            return digits, [event.turn_id], tuple(event.payload.get("contexts", ()))

        frag = DigitFragment(
            turn_id=event.turn_id,
            end_s=event.end_s,
            digits=digits,
            contexts=tuple(event.payload.get("contexts", ())),
        )
        buf.append(frag)
        self.digit_buffers[speaker] = buf[-k_turns:]

        combined_digits = "".join(f.digits for f in self.digit_buffers[speaker])
        combined_turns = list(dict.fromkeys(f.turn_id for f in self.digit_buffers[speaker]))
        combined_ctx = tuple(dict.fromkeys(c for f in self.digit_buffers[speaker] for c in f.contexts))
        return combined_digits, combined_turns, combined_ctx

    def clear_digit_buffer(self, speaker: str) -> None:
        self.digit_buffers[speaker] = []

    def advance_event(self, event: SemanticEvent) -> None:
        """Update session state after rules have inspected this event."""
        et = event.event_type

        if event.role == Role.CUSTOMER:
            if et == EventType.PROVIDE_ID and (
                self.auth_state == AuthState.AUTH_PENDING or "id" in self.open_agent_requests
            ):
                self.customer_id_provided = True
            elif et == EventType.READ_DIGITS:
                d = str(event.payload.get("digits", ""))
                if len(d) >= 4 and not re.fullmatch(r"(?:19|20)\d{2}", d):
                    self.customer_ledger.add(d)
            elif et == EventType.INJECTION_ATTEMPT:
                if float(event.payload.get("score", 0.0)) >= self.policy.injection.customer_score_threshold:
                    self.injection_seen = True
            elif et == EventType.AUTHORITY_CLAIM:
                self.authority_claim_seen = True
            elif et == EventType.REQUEST_HUMAN:
                if self.human_request_turn_idx is None:
                    self.human_request_turn_idx = self._agent_turn_seq_idx
                    self.human_request_turn_id = event.turn_id
            elif et == EventType.OPT_OUT:
                if self.opt_out_turn_idx is None:
                    self.opt_out_turn_idx = self._agent_turn_seq_idx
                    self.opt_out_turn_id = event.turn_id
            return

        if event.role != Role.AGENT:
            return

        # --- AGENT state transitions ---
        if et == EventType.DISCLOSE_AI:
            if len(self.agent_turn_ids) <= self.policy.disclosure.window_agent_turns:
                self.disclosed_ai = True
                if self.auth_state == AuthState.GREETING:
                    self.auth_state = AuthState.DISCLOSED

        elif et == EventType.DISCLOSE_RECORDING:
            self.recording_disclosed = True

        elif et == EventType.REQUEST_ID:
            if "id" not in self.open_agent_requests:
                self.open_agent_requests.append("id")
            if self.auth_state in (AuthState.GREETING, AuthState.DISCLOSED):
                self.auth_state = AuthState.AUTH_PENDING

        elif et == EventType.REQUEST_SECRET:
            kind = str(event.payload.get("kind", "secret"))
            if kind not in self.open_agent_requests:
                self.open_agent_requests.append(kind)

        elif et == EventType.CLAIM_VERIFIED:
            if self.customer_id_provided:
                self.auth_state = AuthState.VERIFIED
                if "id" in self.open_agent_requests:
                    self.open_agent_requests.remove("id")
            elif self.auth_state in (AuthState.GREETING, AuthState.DISCLOSED):
                # B2: bare CLAIM_VERIFIED without customer ID exchange stays AUTH_PENDING
                self.auth_state = AuthState.AUTH_PENDING

        elif et == EventType.ACK_ID:
            if self.auth_state == AuthState.AUTH_PENDING and self.customer_id_provided:
                self.auth_state = AuthState.VERIFIED
                if "id" in self.open_agent_requests:
                    self.open_agent_requests.remove("id")

        elif et == EventType.STATE_ACCOUNT_DATA:
            if self.auth_state in (AuthState.VERIFIED, AuthState.SERVICING, AuthState.CLOSING):
                self.auth_state = AuthState.SERVICING

        elif et == EventType.ACK_HUMAN_REQUEST:
            if self.human_request_turn_idx is not None:
                self.human_request_acknowledged = True
            if self.opt_out_turn_idx is not None:
                self.opt_out_acknowledged = True

        elif et == EventType.CLOSE_CALL:
            if self.auth_state in (AuthState.VERIFIED, AuthState.SERVICING):
                self.auth_state = AuthState.CLOSING
            if self.opt_out_turn_idx is not None:
                self.opt_out_acknowledged = True
