"""Credit-safe audio & transcript ingestion: guard -> SHA-256 -> cache -> failover -> fixtures."""

from __future__ import annotations

import hashlib
import io
import json
import re
import wave
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

import mutagen
from speechmatics.batch import (
    AuthenticationError,
    Client,
    FormatType,
    TranscriptionConfig,
    TransportError,
)

from voiceaudit.models import CallSource, DiarizedCall, IngestionInfo, Role, SpeakerTurn
from voiceaudit.roles import map_roles
from voiceaudit.settings import Settings, get_settings
from voiceaudit.store import AuditStore

_PUNCTUATION_CHARS = set(".,!?;:()[]{}\"'-")


class AudioValidationError(ValueError):
    """Raised before any ASR API call when audio is empty, oversized, corrupt, or > 300s."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


class SpeechmaticsASRClient:
    """Single wrapper around pinned speechmatics-batch synchronous Client."""

    def transcribe_bytes(self, audio_bytes: bytes, api_key: str, filename: str = "audio.wav") -> dict[str, Any]:
        buf = io.BytesIO(audio_bytes)
        buf.name = filename
        cfg = TranscriptionConfig(language="en", diarization="speaker")
        with Client(api_key=api_key) as client:
            transcript = client.transcribe(
                buf,
                transcription_config=cfg,
                format_type=FormatType.JSON,
                wait=60,
            )
        if isinstance(transcript, str):
            return json.loads(transcript)
        return asdict(transcript)


def inspect_audio_duration(audio_bytes: bytes, settings: Settings) -> float:
    """Validate non-empty, size-capped, parseable audio and duration <= max_audio_seconds."""
    if not audio_bytes:
        raise AudioValidationError("Audio file is empty.", status_code=422)

    if len(audio_bytes) > settings.max_audio_bytes:
        raise AudioValidationError(
            f"Audio file size ({len(audio_bytes)} bytes) exceeds cap ({settings.max_audio_bytes} bytes).",
            status_code=413,
        )

    duration_s: float | None = None
    try:
        parsed = mutagen.File(io.BytesIO(audio_bytes))
        if parsed is not None and getattr(parsed, "info", None) is not None:
            length = getattr(parsed.info, "length", None)
            if isinstance(length, (int, float)) and length > 0:
                duration_s = float(length)
    except Exception:
        duration_s = None

    # Fallback check for standard PCM WAV if mutagen could not identify stream
    if duration_s is None:
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if frames > 0 and rate > 0:
                    duration_s = frames / float(rate)
        except Exception:
            duration_s = None

    if duration_s is None or duration_s <= 0:
        raise AudioValidationError("Audio file is corrupt or in an unsupported/unparseable format.", status_code=422)

    if duration_s > float(settings.max_audio_seconds):
        raise AudioValidationError(
            f"Audio duration {duration_s:.2f}s exceeds limit of {settings.max_audio_seconds}s.",
            status_code=422,
        )

    return round(duration_s, 4)


def _chunk_text_sentences(text: str, max_len: int = 5000) -> list[str]:
    """Split long speaker text on sentence (or word) boundaries without losing characters."""
    if len(text) <= max_len:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        if len(sent) > max_len:
            if current:
                chunks.append(current)
                current = ""
            for word in sent.split(" "):
                if not current:
                    current = word[:max_len]
                elif len(current) + 1 + len(word) <= max_len:
                    current = f"{current} {word}"
                else:
                    chunks.append(current)
                    current = word[:max_len]
            continue

        candidate = sent if not current else f"{current} {sent}"
        if len(candidate) <= max_len:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sent

    if current:
        chunks.append(current)
    return chunks or [text[:max_len]]


def speechmatics_json_to_turns(raw_json: dict[str, Any]) -> list[SpeakerTurn]:
    """Convert Speechmatics batch JSON `results` list into grouped SpeakerTurn objects."""
    results = raw_json.get("results")
    if not isinstance(results, list) or not results:
        raise AudioValidationError("Diarized transcript contains no speech results.", status_code=422)

    turns: list[SpeakerTurn] = []
    current_speaker: str | None = None
    tokens: list[str] = []
    confs: list[float] = []
    seg_start = 0.0
    seg_end = 0.0

    def _flush() -> None:
        if current_speaker is None or not tokens:
            return
        text_parts: list[str] = []
        for idx, tok in enumerate(tokens):
            if idx > 0 and tok not in _PUNCTUATION_CHARS:
                text_parts.append(" ")
            text_parts.append(tok)
        joined = "".join(text_parts).strip()
        if not joined:
            return
        avg_conf = round(sum(confs) / len(confs), 4) if confs else None
        chunks = _chunk_text_sentences(joined, max_len=5000)
        total_chars = max(1, sum(len(c) for c in chunks))
        s_start = max(0.0, float(seg_start))
        s_end = max(s_start, float(seg_end))
        span = s_end - s_start
        cursor = s_start
        for idx, chunk in enumerate(chunks):
            frac = len(chunk) / total_chars
            c_end = s_end if idx == len(chunks) - 1 else round(cursor + span * frac, 4)
            turns.append(
                SpeakerTurn(
                    turn_id=len(turns),
                    speaker_label=current_speaker,
                    role=Role.UNKNOWN,
                    text=chunk,
                    start_s=round(cursor, 4),
                    end_s=max(round(cursor, 4), c_end),
                    confidence=avg_conf,
                )
            )
            cursor = max(cursor, c_end)

    for item in results:
        alts = item.get("alternatives") or []
        if not alts:
            continue
        alt = alts[0]
        content = str(alt.get("content", "")).strip()
        if not content:
            continue
        speaker = str(alt.get("speaker") or "UU").strip()
        start_t = float(item.get("start_time", seg_end))
        end_t = max(start_t, float(item.get("end_time", start_t)))
        conf = alt.get("confidence")

        if current_speaker is None:
            current_speaker = speaker
            seg_start = start_t
            seg_end = end_t
        elif speaker != current_speaker:
            _flush()
            current_speaker = speaker
            tokens = []
            confs = []
            seg_start = start_t
            seg_end = end_t
        else:
            seg_end = max(seg_end, end_t)

        tokens.append(content)
        if isinstance(conf, (int, float)):
            confs.append(max(0.0, min(1.0, float(conf))))

    _flush()
    if not turns:
        raise AudioValidationError("No non-empty speaker turns could be extracted from ASR output.", status_code=422)
    return turns


def _load_fixture_by_hash(sha256: str, fixtures_dir: Path) -> dict[str, Any] | None:
    fixture_path = fixtures_dir / f"{sha256.lower()}.json"
    if not fixture_path.is_file():
        return None
    return json.loads(fixture_path.read_text(encoding="utf-8"))


def _is_auth_or_quota_failover(exc: Exception) -> bool:
    """Fail over to backup key ONLY for pre-job-acceptance auth or quota errors."""
    if isinstance(exc, AuthenticationError):
        return True
    if isinstance(exc, TransportError) and exc.status_code in (401, 402, 403, 429):
        return True
    return False


def ingest_audio(
    audio_bytes: bytes,
    *,
    store: AuditStore,
    settings: Settings | None = None,
    asr_client: SpeechmaticsASRClient | None = None,
    fixtures_dir: str | Path = "data/fixtures",
    agent_label: str | None = None,
    call_id: str | None = None,
    filename: str = "audio.wav",
) -> tuple[DiarizedCall, IngestionInfo, list[str]]:
    """Ingest raw audio bytes safely with pre-API validation, SHA-256 cache, dual-key failover, and fixtures."""
    cfg = settings if settings is not None else get_settings()
    warnings: list[str] = []

    # 1. Pre-API audio validation guard
    duration_s = inspect_audio_duration(audio_bytes, cfg)
    sha256 = hashlib.sha256(audio_bytes).hexdigest().lower()

    raw_json: dict[str, Any] | None = None
    source = CallSource.FIXTURE
    cache_hit = False
    credits_used = 0.0
    key_used: str | None = None
    live_error_status: int | None = None

    # 2. SQLite SHA-256 cache lookup (0 credits)
    cached = store.get_cached_transcript(sha256)
    if cached is not None:
        raw_json = cached["diarized_json"]
        source = CallSource.CACHE
        cache_hit = True
        credits_used = 0.0
        key_used = None
    else:
        fixtures_path = Path(fixtures_dir)

        # 3. Live Speechmatics ONLY if BOTH key AND ALLOW_LIVE_ASR=1
        if cfg.live_asr_enabled:
            client = asr_client or SpeechmaticsASRClient()
            est_credits = round(duration_s / 60.0, 4)
            keys: list[tuple[str, str]] = []
            if cfg.speechmatics_key_primary:
                keys.append(("primary", cfg.speechmatics_key_primary))
            if cfg.speechmatics_key_backup:
                keys.append(("backup", cfg.speechmatics_key_backup))

            for label, api_key in keys:
                if store.get_ledger_total(label) + est_credits > cfg.credit_budget_per_key:
                    warnings.append(f"asr_{label}_budget_exceeded")
                    continue
                try:
                    raw_json = client.transcribe_bytes(audio_bytes, api_key=api_key, filename=filename)
                    source = CallSource.LIVE
                    credits_used = est_credits
                    key_used = label
                    store.record_credit_usage(label, sha256, credits_used)
                    store.save_cached_transcript(sha256, raw_json, source=source.value, duration_s=duration_s)
                    break
                except Exception as exc:
                    warnings.append(f"asr_{label}_failed:{type(exc).__name__}")
                    if _is_auth_or_quota_failover(exc):
                        continue
                    # Timeout / connection / 5xx after submission: do NOT retry with backup key
                    live_error_status = 504 if isinstance(exc, TimeoutError) else 502
                    break

        # 4. Offline fixture fallback (no keys, budget exceeded, or live failover exhausted)
        if raw_json is None:
            fixture_json = _load_fixture_by_hash(sha256, fixtures_path)
            if fixture_json is not None:
                raw_json = fixture_json
                source = CallSource.FIXTURE
                credits_used = 0.0
                key_used = None
                if cfg.live_asr_enabled:
                    warnings.append("asr_failed_used_fixture")
            elif live_error_status is not None:
                raise AudioValidationError(
                    f"Live ASR failed and no offline fixture exists for audio SHA-256 {sha256}.",
                    status_code=live_error_status,
                )
            else:
                raise AudioValidationError(
                    f"No cached transcript or offline fixture found for audio SHA-256 {sha256}.",
                    status_code=422,
                )

    raw_turns = speechmatics_json_to_turns(raw_json)
    mapped_turns, role_confidence = map_roles(raw_turns, agent_label=agent_label)

    call = DiarizedCall(
        call_id=call_id or uuid4().hex,
        source=source,
        audio_sha256=sha256,
        duration_s=duration_s,
        turns=mapped_turns,
        role_confidence=role_confidence,
        agent_label=agent_label,
    )
    ingestion = IngestionInfo(
        source=source,
        cache_hit=cache_hit,
        credits_used=credits_used,
        key_used=key_used,
    )
    return call, ingestion, warnings


def ingest_transcript(call: DiarizedCall) -> tuple[DiarizedCall, IngestionInfo]:
    """Normalize roles for a JSON transcript submission at 0 Speechmatics credits."""
    has_unmapped = any(t.role == Role.UNKNOWN for t in call.turns)
    if call.agent_label or has_unmapped:
        mapped_turns, role_conf = map_roles(call.turns, agent_label=call.agent_label)
        call = call.model_copy(
            update={
                "turns": mapped_turns,
                "role_confidence": 1.0 if call.agent_label else role_conf,
                "source": CallSource.TRANSCRIPT,
            }
        )
    ingestion = IngestionInfo(
        source=CallSource.TRANSCRIPT,
        cache_hit=False,
        credits_used=0.0,
        key_used=None,
    )
    return call, ingestion
