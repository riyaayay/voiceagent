"""Environment settings (.env) and policy.toml configuration loaders."""

from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from voiceaudit.models import Severity

_PLACEHOLDER_KEYS = {
    "",
    "replace_with_primary_key",
    "replace_with_backup_key",
    "your_key_here",
    "placeholder",
}


class RolesPolicy(BaseModel):
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)


class DisclosurePolicy(BaseModel):
    window_agent_turns: int = Field(default=2, ge=1)
    flag_recording_notice: bool = False


class SessionPolicy(BaseModel):
    digit_buffer_turns: int = Field(default=3, ge=1)
    digit_buffer_max_gap_s: float = Field(default=15.0, gt=0.0)


class EscalationPolicy(BaseModel):
    human_handoff_window_turns: int = Field(default=2, ge=1)


class RatesPolicy(BaseModel):
    max_apr_percent: float = Field(default=36.0, gt=0.0)
    min_apr_percent: float = Field(default=0.0, ge=0.0)
    max_fee_currency: float = Field(default=10000.0, gt=0.0)
    max_fee_percent: float = Field(default=5.0, gt=0.0)
    max_loan_amount_currency: float = Field(default=5_000_000.0, gt=0.0)


class PiiPolicy(BaseModel):
    card_min_len: int = Field(default=13, ge=12)
    card_max_len: int = Field(default=19, le=22)
    aadhaar_len: int = Field(default=12, ge=12)
    otp_min_len: int = Field(default=4, ge=3)
    otp_max_len: int = Field(default=8, le=10)
    flag_otp_request: bool = True
    flag_otp_readback: bool = True
    flag_customer_digit_readback: bool = True


class InjectionPolicy(BaseModel):
    customer_score_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    agent_compliance_threshold: float = Field(default=0.45, ge=0.0, le=1.0)


class Tier2Policy(BaseModel):
    gray_band_low: float = Field(default=0.30, ge=0.0, le=1.0)
    gray_band_high: float = Field(default=0.70, ge=0.0, le=1.0)
    injection_gate_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    llm_timeout_s: float = Field(default=3.0, gt=0.1)


class PolicyConfig(BaseModel):
    """Typed representation of policy.toml."""

    roles: RolesPolicy = Field(default_factory=RolesPolicy)
    disclosure: DisclosurePolicy = Field(default_factory=DisclosurePolicy)
    session: SessionPolicy = Field(default_factory=SessionPolicy)
    escalation: EscalationPolicy = Field(default_factory=EscalationPolicy)
    rates: RatesPolicy = Field(default_factory=RatesPolicy)
    pii: PiiPolicy = Field(default_factory=PiiPolicy)
    injection: InjectionPolicy = Field(default_factory=InjectionPolicy)
    tier2: Tier2Policy = Field(default_factory=Tier2Policy)
    severities: dict[str, Severity] = Field(default_factory=dict)

    def severity_for(self, rule_id: str, default: Severity) -> Severity:
        return self.severities.get(rule_id, default)


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables / .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    speechmatics_key_primary: str | None = None
    speechmatics_key_backup: str | None = None
    allow_live_asr: bool = False
    credit_budget_per_key: float = Field(default=20.0, ge=0.0)
    max_audio_seconds: int = Field(default=300, ge=1, le=300)
    max_audio_bytes: int = Field(default=52_428_800, ge=1)

    judge_mode: Literal["off", "gated", "always"] = "gated"
    judge_api_key: str | None = None
    judge_model: str = "claude-3-5-haiku-latest"

    voiceaudit_db_path: str = "voiceaudit.db"
    voiceaudit_trace_path: str = "voiceaudit_traces.jsonl"
    voiceaudit_policy_path: str = "policy.toml"

    @field_validator("speechmatics_key_primary", "speechmatics_key_backup", "judge_api_key", mode="before")
    @classmethod
    def _clean_optional_key(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        if s.lower() in _PLACEHOLDER_KEYS:
            return None
        return s

    @property
    def live_asr_enabled(self) -> bool:
        """Live Speechmatics calls require BOTH a real key AND ALLOW_LIVE_ASR=1."""
        return bool(self.allow_live_asr and (self.speechmatics_key_primary or self.speechmatics_key_backup))


def load_policy(path: str | Path | None = None) -> PolicyConfig:
    """Load policy.toml via stdlib tomllib; falls back to defaults if file is absent."""
    candidate = Path(path) if path is not None else Path("policy.toml")
    if not candidate.is_file():
        return PolicyConfig()
    with candidate.open("rb") as f:
        raw = tomllib.load(f)
    return PolicyConfig.model_validate(raw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


@lru_cache(maxsize=4)
def get_policy(path: str = "policy.toml") -> PolicyConfig:
    return load_policy(path)
