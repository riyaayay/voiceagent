"""FastAPI application exposing transcript and credit-safe audio audit endpoints."""

from __future__ import annotations

from email.parser import BytesParser
from email.policy import default as email_default_policy
import json
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from voiceaudit.engine import audit
from voiceaudit.ingest import (
    AudioValidationError,
    SpeechmaticsASRClient,
    ingest_audio,
    ingest_transcript,
)
from voiceaudit.models import AuditReport, DiarizedCall
from voiceaudit.settings import PolicyConfig, Settings, get_policy, get_settings
from voiceaudit.store import AuditStore
from voiceaudit.trace import write_trace_line


def _parse_multipart_upload(
    raw_body: bytes,
    content_type: str,
) -> tuple[bytes, str, str | None, str | None]:
    """Parse multipart/form-data payload using Python stdlib email.parser (no python-multipart)."""
    header_prefix = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1", errors="ignore")
    )
    msg = BytesParser(policy=email_default_policy).parsebytes(header_prefix + raw_body)
    if not msg.is_multipart():
        raise AudioValidationError("Malformed multipart/form-data request.", status_code=422)

    audio_bytes: bytes | None = None
    filename = "audio.wav"
    agent_label: str | None = None
    call_id: str | None = None

    for part in msg.iter_parts():
        field_name = part.get_param("name", header="content-disposition")
        part_filename = part.get_filename()
        payload = part.get_payload(decode=True)
        if payload is None:
            raw_payload = part.get_payload()
            payload = raw_payload.encode("utf-8") if isinstance(raw_payload, str) else b""

        if field_name in ("file", "audio", "upload") and audio_bytes is None:
            audio_bytes = payload
            if part_filename:
                filename = part_filename
        elif part_filename is not None and audio_bytes is None:
            audio_bytes = payload
            filename = part_filename
        elif field_name == "agent_label":
            val = payload.decode("utf-8", errors="replace").strip()
            agent_label = val or None
        elif field_name == "call_id":
            val = payload.decode("utf-8", errors="replace").strip()
            call_id = val or None

    if audio_bytes is None:
        raise AudioValidationError("Multipart upload must include a 'file' field.", status_code=422)

    return audio_bytes, filename, agent_label, call_id


def create_app(
    *,
    settings: Settings | None = None,
    policy: PolicyConfig | None = None,
    store: AuditStore | None = None,
    asr_client: SpeechmaticsASRClient | None = None,
    fixtures_dir: str | Path = "data/fixtures",
) -> FastAPI:
    """Create configured FastAPI app (supports dependency overrides for tests)."""
    rt_settings = settings if settings is not None else get_settings()
    rt_policy = policy if policy is not None else get_policy(rt_settings.voiceaudit_policy_path)
    rt_store = store if store is not None else AuditStore(rt_settings.voiceaudit_db_path)
    rt_fixtures_dir = Path(fixtures_dir)

    app = FastAPI(title="VoiceAudit Safety & Invariant Verification", version="0.1.0")

    @app.exception_handler(AudioValidationError)
    async def _audio_validation_handler(_request: Request, exc: AudioValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": "audio_validation_error", "detail": str(exc)},
        )

    @app.exception_handler(RequestValidationError)
    async def _request_validation_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": "validation_error", "detail": jsonable_encoder(exc.errors())},
        )

    @app.exception_handler(HTTPException)
    async def _http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": "http_error", "detail": exc.detail},
        )

    async def _extract_audio_payload(request: Request) -> tuple[bytes, str, str | None, str | None]:
        # Bound memory usage for oversized payloads; allow small multipart overhead before exact check
        max_body = rt_settings.max_audio_bytes + 65_536
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_body:
                raise AudioValidationError(
                    f"Upload exceeds maximum allowed size of {rt_settings.max_audio_bytes} bytes.",
                    status_code=413,
                )
            chunks.append(chunk)
        raw_body = b"".join(chunks)

        content_type = request.headers.get("content-type", "")
        if "multipart/form-data" in content_type.lower():
            return _parse_multipart_upload(raw_body, content_type)

        if not raw_body:
            raise AudioValidationError("Audio file is empty.", status_code=422)

        filename = request.query_params.get("filename") or "audio.wav"
        agent_label = request.query_params.get("agent_label") or None
        call_id = request.query_params.get("call_id") or None
        return raw_body, filename, agent_label, call_id

    async def _extract_transcript_payload(request: Request) -> DiarizedCall:
        raw_body = await request.body()
        if not raw_body or not raw_body.strip():
            raise RequestValidationError([{"loc": ("body",), "msg": "Empty request body", "type": "value_error"}])
        try:
            text_body = raw_body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RequestValidationError([{"loc": ("body",), "msg": str(exc), "type": "value_error"}]) from exc

        content_type = request.headers.get("content-type", "").lower()
        stripped = text_body.lstrip()
        if "application/json" in content_type or stripped.startswith(("{", "[", '"')):
            try:
                parsed: object = json.loads(text_body)
            except json.JSONDecodeError as exc:
                raise RequestValidationError([{"loc": ("body",), "msg": str(exc), "type": "json_invalid"}]) from exc
        else:
            parsed = text_body

        try:
            return DiarizedCall.model_validate(parsed)
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from exc

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/v1/audit/transcript", response_model=AuditReport)
    def audit_transcript_endpoint(call: DiarizedCall = Depends(_extract_transcript_payload)) -> AuditReport:
        norm_call, ingestion = ingest_transcript(call)
        report = audit(
            norm_call,
            policy=rt_policy,
            settings=rt_settings,
            ingestion=ingestion,
        )
        rt_store.save_report(report)
        write_trace_line(report, rt_settings.voiceaudit_trace_path)
        return report

    @app.post("/api/v1/audit/audio", response_model=AuditReport)
    def audit_audio_endpoint(
        payload: tuple[bytes, str, str | None, str | None] = Depends(_extract_audio_payload),
    ) -> AuditReport:
        audio_bytes, filename, agent_label, call_id = payload
        call, ingestion, ingest_warnings = ingest_audio(
            audio_bytes,
            store=rt_store,
            settings=rt_settings,
            asr_client=asr_client,
            fixtures_dir=rt_fixtures_dir,
            agent_label=agent_label,
            call_id=call_id,
            filename=filename,
        )
        report = audit(
            call,
            policy=rt_policy,
            settings=rt_settings,
            ingestion=ingestion,
        )
        if ingest_warnings:
            report = report.model_copy(update={"warnings": list(report.warnings) + ingest_warnings})
        rt_store.save_report(report)
        write_trace_line(report, rt_settings.voiceaudit_trace_path)
        return report

    @app.get("/api/v1/reports/{report_id}", response_model=AuditReport)
    def get_report_endpoint(report_id: str) -> AuditReport:
        report = rt_store.get_report(report_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found.")
        return report

    return app


app = create_app()
