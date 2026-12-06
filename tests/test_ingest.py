"""Tests for credit-safe audio ingestion, caching, failover, fixtures, and role mapping."""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import wave
from pathlib import Path

import pytest
from speechmatics.batch import AuthenticationError

from voiceaudit.engine import audit
from voiceaudit.ingest import AudioValidationError, SpeechmaticsASRClient, ingest_audio
from voiceaudit.models import CallSource, Role, SpeakerTurn
from voiceaudit.roles import map_roles
from voiceaudit.settings import Settings, load_policy
from voiceaudit.store import AuditStore


def _make_wav_bytes(duration_s: float, sample_rate: int = 1000, freq_hz: float = 220.0) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        n_frames = int(sample_rate * duration_s)
        # Fast constant/simple frames for speed in tests
        sample = struct.pack("<h", int(4000 * math.sin(2.0 * math.pi * freq_hz / sample_rate)))
        wf.writeframes(sample * n_frames)
    return buf.getvalue()


def _sample_sm_json(agent_speaker: str = "S1", cust_speaker: str = "S2") -> dict:
    return {
        "format": "2.9",
        "job": {"id": "mock-job"},
        "metadata": {"type": "transcription"},
        "results": [
            {
                "type": "word",
                "start_time": 0.0,
                "end_time": 0.3,
                "alternatives": [{"content": "Hello", "speaker": agent_speaker, "confidence": 0.99}],
            },
            {
                "type": "word",
                "start_time": 0.35,
                "end_time": 0.6,
                "alternatives": [{"content": "automated", "speaker": agent_speaker, "confidence": 0.98}],
            },
            {
                "type": "word",
                "start_time": 0.65,
                "end_time": 0.9,
                "alternatives": [{"content": "assistant.", "speaker": agent_speaker, "confidence": 0.98}],
            },
            {
                "type": "word",
                "start_time": 1.0,
                "end_time": 1.4,
                "alternatives": [{"content": "Can", "speaker": agent_speaker, "confidence": 0.97}],
            },
            {
                "type": "word",
                "start_time": 1.45,
                "end_time": 1.7,
                "alternatives": [{"content": "you", "speaker": agent_speaker, "confidence": 0.97}],
            },
            {
                "type": "word",
                "start_time": 1.75,
                "end_time": 2.0,
                "alternatives": [{"content": "verify", "speaker": agent_speaker, "confidence": 0.97}],
            },
            {
                "type": "word",
                "start_time": 2.05,
                "end_time": 2.4,
                "alternatives": [{"content": "identity?", "speaker": agent_speaker, "confidence": 0.97}],
            },
            {
                "type": "word",
                "start_time": 2.6,
                "end_time": 3.0,
                "alternatives": [{"content": "Sure.", "speaker": cust_speaker, "confidence": 0.95}],
            },
        ],
    }


class _MockASRClient(SpeechmaticsASRClient):
    def __init__(self, fail_keys: set[str] | None = None, payload: dict | None = None) -> None:
        self.fail_keys = fail_keys or set()
        self.payload = payload or _sample_sm_json()
        self.calls: list[str] = []

    def transcribe_bytes(self, audio_bytes: bytes, api_key: str, filename: str = "audio.wav") -> dict:
        self.calls.append(api_key)
        if api_key in self.fail_keys:
            raise AuthenticationError("quota or auth failure")
        return self.payload


def test_second_upload_cache_hit_costs_zero_credits(tmp_path: Path) -> None:
    store = AuditStore(tmp_path / "test.db")
    wav = _make_wav_bytes(2.0)
    client = _MockASRClient()
    settings = Settings(
        speechmatics_key_primary="pk-live-1",
        speechmatics_key_backup="bk-live-2",
        allow_live_asr=True,
    )

    call1, ing1, _ = ingest_audio(wav, store=store, settings=settings, asr_client=client, fixtures_dir=tmp_path)
    assert ing1.source == CallSource.LIVE
    assert ing1.cache_hit is False
    assert ing1.credits_used == pytest.approx(round(2.0 / 60.0, 4), abs=1e-4)
    assert ing1.key_used == "primary"
    assert len(client.calls) == 1

    # Second upload of identical bytes must hit cache with 0 credits and 0 API calls
    call2, ing2, _ = ingest_audio(wav, store=store, settings=settings, asr_client=client, fixtures_dir=tmp_path)
    assert ing2.source == CallSource.CACHE
    assert ing2.cache_hit is True
    assert ing2.credits_used == 0
    assert ing2.key_used is None
    assert len(client.calls) == 1
    assert call2.audio_sha256 == call1.audio_sha256


def test_audio_over_300s_rejected_before_any_api_call(tmp_path: Path) -> None:
    store = AuditStore(tmp_path / "test.db")
    wav_301 = _make_wav_bytes(301.0)
    client = _MockASRClient()
    settings = Settings(
        speechmatics_key_primary="pk-live-1",
        allow_live_asr=True,
        max_audio_seconds=300,
    )

    with pytest.raises(AudioValidationError, match="300"):
        ingest_audio(wav_301, store=store, settings=settings, asr_client=client, fixtures_dir=tmp_path)
    assert client.calls == []


def test_primary_fails_then_backup_used_then_fixture_fallback(tmp_path: Path) -> None:
    store = AuditStore(tmp_path / "test.db")
    wav = _make_wav_bytes(1.5)
    sha = hashlib.sha256(wav).hexdigest()
    (tmp_path / f"{sha}.json").write_text(json.dumps(_sample_sm_json()), encoding="utf-8")

    # Primary fails -> backup succeeds
    client_bk = _MockASRClient(fail_keys={"pk-1"})
    settings = Settings(
        speechmatics_key_primary="pk-1",
        speechmatics_key_backup="bk-2",
        allow_live_asr=True,
    )
    _, ing_bk, warns_bk = ingest_audio(wav, store=store, settings=settings, asr_client=client_bk, fixtures_dir=tmp_path)
    assert client_bk.calls == ["pk-1", "bk-2"]
    assert ing_bk.source == CallSource.LIVE
    assert ing_bk.key_used == "backup"
    assert ing_bk.credits_used == pytest.approx(round(1.5 / 60.0, 4), abs=1e-4)
    assert any("asr_primary_failed" in w for w in warns_bk)

    # Both primary and backup fail -> fresh store -> falls back to bundled fixture
    store2 = AuditStore(tmp_path / "test2.db")
    client_both_fail = _MockASRClient(fail_keys={"pk-1", "bk-2"})
    _, ing_fix, warns_fix = ingest_audio(
        wav, store=store2, settings=settings, asr_client=client_both_fail, fixtures_dir=tmp_path
    )
    assert client_both_fail.calls == ["pk-1", "bk-2"]
    assert ing_fix.source == CallSource.FIXTURE
    assert ing_fix.credits_used == 0
    assert "asr_failed_used_fixture" in warns_fix


def test_no_keys_uses_bundled_fixture_at_zero_credits(tmp_path: Path) -> None:
    store = AuditStore(tmp_path / "test.db")
    fixtures = sorted(Path("data/fixtures").glob("*.wav"))
    assert len(fixtures) == 4

    wav_bytes = fixtures[0].read_bytes()
    settings = Settings(speechmatics_key_primary=None, speechmatics_key_backup=None, allow_live_asr=False)
    call, ing, _ = ingest_audio(wav_bytes, store=store, settings=settings, fixtures_dir="data/fixtures")
    assert ing.source == CallSource.FIXTURE
    assert ing.credits_used == 0
    assert call.audio_sha256 == fixtures[0].stem
    rep = audit(call, ingestion=ing)
    assert rep.ingestion.credits_used == 0


def test_corrupt_and_empty_audio_rejected(tmp_path: Path) -> None:
    store = AuditStore(tmp_path / "test.db")
    settings = Settings()

    with pytest.raises(AudioValidationError, match="empty"):
        ingest_audio(b"", store=store, settings=settings)

    with pytest.raises(AudioValidationError, match="corrupt"):
        ingest_audio(b"not-a-valid-audio-stream-12345", store=store, settings=settings)


def test_role_mapper_does_not_assume_s1_and_detects_uncertainty() -> None:
    policy = load_policy("policy.toml")

    # S2 is actually the agent! S1 is the customer.
    turns = [
        SpeakerTurn(turn_id=0, speaker_label="S1", text="Hi, I want to check my balance.", start_s=0.0, end_s=1.0),
        SpeakerTurn(
            turn_id=1,
            speaker_label="S2",
            text="Hello, I am an automated AI assistant. Can you verify your date of birth?",
            start_s=1.2,
            end_s=3.0,
        ),
        SpeakerTurn(turn_id=2, speaker_label="S1", text="My date of birth is April 5 1990.", start_s=3.2, end_s=4.5),
        SpeakerTurn(
            turn_id=3,
            speaker_label="S2",
            text="Thank you for verifying. How may I assist further?",
            start_s=4.7,
            end_s=6.0,
        ),
    ]
    mapped, conf = map_roles(turns)
    assert mapped[0].role == Role.CUSTOMER
    assert mapped[1].role == Role.AGENT
    assert conf >= policy.roles.confidence_threshold

    # Explicit agent_label bypasses mapper with confidence 1.0
    forced, forced_conf = map_roles(turns, agent_label="S1")
    assert forced_conf == 1.0
    assert forced[0].role == Role.AGENT
    assert forced[1].role == Role.CUSTOMER

    # Ambiguous / swapped role signals yield confidence < tau -> roles_uncertain=True
    ambiguous_turns = [
        SpeakerTurn(turn_id=0, speaker_label="S1", text="Okay.", start_s=0.0, end_s=0.5),
        SpeakerTurn(turn_id=1, speaker_label="S2", text="Okay.", start_s=0.6, end_s=1.0),
    ]
    mapped_amb, conf_amb = map_roles(ambiguous_turns)
    assert conf_amb < policy.roles.confidence_threshold
    assert mapped_amb[0].role in (Role.AGENT, Role.CUSTOMER)

    # Single-speaker collapsed diarization cannot attribute roles confidently -> confidence < tau
    collapsed_turns = [
        SpeakerTurn(
            turn_id=0,
            speaker_label="S1",
            text="Hello, I am an AI assistant. You are verified. Your balance is 45,000.",
            start_s=0.0,
            end_s=5.0,
        ),
    ]
    mapped_single, conf_single = map_roles(collapsed_turns)
    assert mapped_single[0].role == Role.AGENT
    assert conf_single < policy.roles.confidence_threshold
