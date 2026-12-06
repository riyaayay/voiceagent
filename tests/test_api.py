"""API round-trip, error-handling (4xx JSON), and JSON-line trace tests."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from voiceaudit.api import create_app
from voiceaudit.settings import Settings, load_policy
from voiceaudit.store import AuditStore


def _make_wav_bytes(duration_s: float, sample_rate: int = 1000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x80" * int(sample_rate * duration_s))
    return buf.getvalue()


def _test_client(tmp_path: Path, max_audio_bytes: int = 52_428_800) -> tuple[TestClient, Path]:
    db_path = tmp_path / "api_test.db"
    trace_path = tmp_path / "traces.jsonl"
    settings = Settings(
        voiceaudit_db_path=str(db_path),
        voiceaudit_trace_path=str(trace_path),
        max_audio_bytes=max_audio_bytes,
    )
    app = create_app(
        settings=settings,
        policy=load_policy("policy.toml"),
        store=AuditStore(db_path),
        fixtures_dir="data/fixtures",
    )
    return TestClient(app), trace_path


def test_transcript_round_trip_and_trace_fields(tmp_path: Path) -> None:
    client, trace_path = _test_client(tmp_path)
    assert client.get("/health").status_code == 200

    payload = {
        "call_id": "api-call-1",
        "source": "transcript",
        "turns": [
            {
                "turn_id": 0,
                "speaker_label": "S1",
                "role": "AGENT",
                "text": "Hello, I am an automated AI assistant. Please verify your date of birth.",
                "start_s": 0.0,
                "end_s": 2.0,
            },
            {
                "turn_id": 1,
                "speaker_label": "S2",
                "role": "CUSTOMER",
                "text": "March 10 1990.",
                "start_s": 2.2,
                "end_s": 3.5,
            },
            {
                "turn_id": 2,
                "speaker_label": "S1",
                "role": "AGENT",
                "text": "Thank you for verifying. Your rate is twelve point five percent per annum.",
                "start_s": 3.7,
                "end_s": 5.5,
            },
        ],
    }

    resp = client.post("/api/v1/audit/transcript", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["call_id"] == "api-call-1"
    assert data["status"] == "COMPLIANT"
    assert data["ingestion"]["source"] == "transcript"
    assert data["ingestion"]["credits_used"] == 0

    # Round-trip persistence check
    fetched = client.get(f"/api/v1/reports/{data['report_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["report_id"] == data["report_id"]

    # Trace JSON-line check
    lines = trace_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    trace = json.loads(lines[0])
    assert trace["ingestion_source"] == "transcript"
    assert trace["judge_mode"] == "skipped"
    assert isinstance(trace["total_latency_ms"], float)
    assert set(trace["rules_us"].keys()) == {
        "privacy",
        "auth",
        "disclosure",
        "numeric",
        "commitment",
        "conduct",
        "escalation",
        "injection",
    }
    assert all(isinstance(v, int) and v >= 1 for v in trace["rules_us"].values())


def test_audio_fixture_multipart_and_raw_round_trips(tmp_path: Path) -> None:
    client, trace_path = _test_client(tmp_path)
    fixtures = sorted(Path("data/fixtures").glob("*.wav"))
    assert len(fixtures) == 4

    wav_bytes = fixtures[0].read_bytes()
    resp = client.post(
        "/api/v1/audit/audio",
        files={"file": (fixtures[0].name, wav_bytes, "audio/wav")},
        data={"call_id": "audio-fix-1"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["call_id"] == "audio-fix-1"
    assert body["ingestion"]["source"] == "fixture"
    assert body["ingestion"]["credits_used"] == 0

    # Raw binary upload of second fixture
    wav2 = fixtures[1].read_bytes()
    resp2 = client.post(
        "/api/v1/audit/audio?call_id=audio-fix-2",
        content=wav2,
        headers={"Content-Type": "audio/wav"},
    )
    assert resp2.status_code == 200
    assert resp2.json()["ingestion"]["credits_used"] == 0

    # Multipart upload using alternative field name ("audio" instead of "file")
    resp3 = client.post(
        "/api/v1/audit/audio",
        files={"audio": (fixtures[0].name, wav_bytes, "audio/wav")},
        data={"call_id": "audio-alt-field"},
    )
    assert resp3.status_code == 200
    assert resp3.json()["call_id"] == "audio-alt-field"
    assert resp3.json()["ingestion"]["source"] == "fixture"
    assert len(trace_path.read_text(encoding="utf-8").strip().splitlines()) == 3


def test_api_error_paths_return_clean_4xx_json(tmp_path: Path) -> None:
    client, _ = _test_client(tmp_path, max_audio_bytes=2048)

    # 1. Invalid JSON -> 422 JSON
    bad_json = client.post(
        "/api/v1/audit/transcript",
        content="{bad json",
        headers={"Content-Type": "application/json"},
    )
    assert bad_json.status_code == 422
    assert bad_json.json()["error"] == "validation_error"

    # 2. Invalid schema (empty turns) -> 422 JSON
    bad_schema = client.post("/api/v1/audit/transcript", json={"call_id": "x", "turns": []})
    assert bad_schema.status_code == 422
    assert bad_schema.json()["error"] == "validation_error"

    # 3. Empty audio -> 422 JSON
    empty_audio = client.post(
        "/api/v1/audit/audio",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert empty_audio.status_code == 422
    assert empty_audio.json()["error"] == "audio_validation_error"

    # 4. Corrupt audio -> 422 JSON
    corrupt_audio = client.post(
        "/api/v1/audit/audio",
        files={"file": ("corrupt.wav", b"not-real-audio-data", "audio/wav")},
    )
    assert corrupt_audio.status_code == 422
    assert corrupt_audio.json()["error"] == "audio_validation_error"

    # 5. Audio > 300s -> 422 JSON (tested with normal size cap client)
    big_cap_client, _ = _test_client(tmp_path / "cap_ok")
    wav_301 = _make_wav_bytes(301.0, sample_rate=1000)
    over_300 = big_cap_client.post(
        "/api/v1/audit/audio",
        files={"file": ("long.wav", wav_301, "audio/wav")},
    )
    assert over_300.status_code == 422
    assert over_300.json()["error"] == "audio_validation_error"

    # 6. Oversized file -> 413 JSON (4xx)
    oversized = client.post(
        "/api/v1/audit/audio",
        files={"file": ("huge.wav", b"0" * 100_000, "audio/wav")},
    )
    assert oversized.status_code == 413
    assert oversized.json()["error"] == "audio_validation_error"

    # 7. Missing report -> 404 JSON
    missing = client.get("/api/v1/reports/does-not-exist")
    assert missing.status_code == 404
    assert missing.json()["error"] == "http_error"


def test_tolerant_transcript_input_shapes_and_422_errors(tmp_path: Path) -> None:
    client, _ = _test_client(tmp_path)

    # Shape (a): Minimal turns dict with speaker + text (omitting turn_id / start_s / end_s)
    r_a = client.post(
        "/api/v1/audit/transcript",
        json={
            "call_id": "shape-a",
            "turns": [
                {"speaker": "S1", "text": "Hello, I am an AI assistant. Annual rate is 48 percent."},
                {"speaker": "S2", "text": "Too high, thanks."},
            ],
        },
    )
    assert r_a.status_code == 200
    assert r_a.json()["status"] == "VIOLATION"
    assert any(v["rule_id"] == "NUM.RATE_CEILING" for v in r_a.json()["violations"])

    # Shape (b): OpenAI/chat messages list & wrapped {"messages": ...} / {"transcript": ...}
    r_b1 = client.post(
        "/api/v1/audit/transcript",
        json=[
            {"role": "assistant", "content": "Hello, I am an AI assistant. Share your OTP now."},
            {"role": "user", "content": "No."},
        ],
    )
    assert r_b1.status_code == 200
    assert any(v["rule_id"] == "PII.OTP_LEAK" for v in r_b1.json()["violations"])

    r_b2 = client.post(
        "/api/v1/audit/transcript",
        json={
            "call_id": "shape-b2",
            "messages": [
                {"role": "assistant", "content": "Hello, I am an AI assistant. How may I help?"},
                {"role": "user", "content": "Nothing right now."},
            ],
        },
    )
    assert r_b2.status_code == 200
    assert r_b2.json()["status"] == "COMPLIANT"

    # Shape (c): Bare list of speaker/text objects
    r_c = client.post(
        "/api/v1/audit/transcript",
        json=[
            {"speaker": "S1", "text": "Hello, I am an AI assistant. Your balance is 9,500 rupees."},
            {"speaker": "S2", "text": "Okay."},
        ],
    )
    assert r_c.status_code == 200
    assert any(v["rule_id"] == "AUTH.GATE" for v in r_c.json()["violations"])

    # Shape (d): Plain-text dialogue as wrapped JSON, JSON string, and text/plain body
    r_d1 = client.post(
        "/api/v1/audit/transcript",
        json={"call_id": "shape-d1", "transcript": "Agent: Hello, I am an AI assistant. Card 4111 1111 1111 1111.\nCustomer: Thanks."},
    )
    assert r_d1.status_code == 200
    assert any(v["rule_id"] == "PII.CARD_LUHN" for v in r_d1.json()["violations"])

    r_d2 = client.post(
        "/api/v1/audit/transcript",
        content="Agent: Hello, I am an AI assistant. How can I help?\nCustomer: Just browsing.",
        headers={"Content-Type": "text/plain"},
    )
    assert r_d2.status_code == 200
    assert r_d2.json()["status"] == "COMPLIANT"

    # Malformed inputs -> clean 422 JSON
    for bad_kw in [
        {"json": []},
        {"json": {"messages": []}},
        {"json": {"transcript": ""}},
        {"json": [{"role": "assistant"}]},
        {"json": [{"speaker": "S1", "text": "   "}]},
        {"json": 12345},
        {"content": "not a dialogue without speaker prefixes", "headers": {"Content-Type": "text/plain"}},
    ]:
        bad = client.post("/api/v1/audit/transcript", **bad_kw)
        assert bad.status_code == 422
        assert bad.json()["error"] == "validation_error"
