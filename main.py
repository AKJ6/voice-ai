import asyncio
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime

# Network defaults — override with HOST / PORT env vars if needed.
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

from dotenv import load_dotenv
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware

from transcription import registry
from transcription.clip_timing import (
    annotate_absolute,
    default_timezone,
    resolve_clip_start,
    resolve_stream_start,
)
from transcription.events import build_timeline
from transcription.live import LiveEventSession
from transcription.streaming import (
    DEFAULT_STREAMING_MODEL,
    get_streaming_transcriber,
)
from transcription.vad import speech_span

# Load .env so cloud transcribers (e.g. Cartesia) can read their API keys.
load_dotenv()


def _env_flag(name: str, default: bool = True) -> bool:
    """Read a boolean toggle from the environment.

    Truthy: ``1/true/yes/on``; falsy: ``0/false/no/off`` (case-insensitive).
    An unset or unrecognized value falls back to ``default``.
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


# Whistle detection can be turned on/off per endpoint via .env (default: on).
# Set e.g. WHISTLE_ANALYZE=false to skip whistle detection on /analyze only.
WHISTLE_DETECT_ENABLED = _env_flag("WHISTLE_DETECT", True)
WHISTLE_ANALYZE_ENABLED = _env_flag("WHISTLE_ANALYZE", True)
WHISTLE_EVENTS_ENABLED = _env_flag("WHISTLE_EVENTS", True)
WHISTLE_LIVE_ENABLED = _env_flag("WHISTLE_LIVE", True)

# Returned in place of a whistle result when detection is disabled for an endpoint.
WHISTLE_DISABLED_MSG = "whistle detection disabled"

app = FastAPI(title="Voice AI — Speech to Text & Sound Detection", version="1.1.0")

# Allow the bundled events.html (opened from file:// or any host) to call the
# API from the browser. Permissive by design — this is a local dev tool.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@contextmanager
def _saved_upload(file: UploadFile, data: bytes):
    """Write an upload to a temp file, yield its path, then clean it up."""
    suffix = os.path.splitext(file.filename or "")[1] or ".wav"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        yield tmp_path
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


async def _run_safely(fn, *args):
    """Run a blocking fn in a worker thread; return (result, error_message)."""
    try:
        return await asyncio.to_thread(fn, *args), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def models():
    """List the speech-to-text models available for transcription."""
    return {
        "default": registry.DEFAULT_MODEL,
        "models": registry.available_models(),
    }


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(registry.DEFAULT_MODEL),
    language: str | None = Form(None),
):
    """Accept an audio file and return its transcription.

    - **file**: the audio to transcribe (wav, mp3, etc.)
    - **model**: which model to use (see GET /models). Defaults to whisper.
    - **language**: optional language hint, e.g. "english".
    """
    try:
        transcriber = registry.get_transcriber(model)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model '{model}'. Available: {registry.available_models()}",
        )

    data = await file.read()
    with _saved_upload(file, data) as tmp_path:
        # Cheap VAD pass first: if there's no speech, skip the model/API entirely
        # (no GPU inference, no paid cloud call) and return an empty transcript.
        if speech_span(tmp_path) is None:
            return {
                "model": model,
                "language": language,
                "text": "",
                "skipped": "no speech detected",
            }
        try:
            text = transcriber.transcribe(tmp_path, language=language)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}")

    return {"model": model, "language": language, "text": text}


@app.get("/detectors")
def detectors():
    """List the sound-event detectors available (e.g. whistle detection)."""
    return {
        "default": registry.DEFAULT_DETECTOR,
        "detectors": registry.available_detectors(),
    }


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    detector: str = Form(registry.DEFAULT_DETECTOR),
):
    """Detect a sound event (e.g. a referee whistle) in an audio file.

    Unlike /transcribe, this does not turn audio into words — use it for
    non-speech sounds that Whisper would otherwise hallucinate (e.g. "shh").

    - **file**: the audio to analyze (wav, mp3, etc.)
    - **detector**: which detector to use (see GET /detectors). Default "whistle".

    Returns the detected events with timestamps, e.g.
    ``{"detector": "whistle", "whistle": true, "count": 1,
       "events": [{"start": 1.2, "end": 1.7, "duration": 0.5, "confidence": 0.9}]}``.

    Whistle detection can be disabled for this endpoint with ``WHISTLE_DETECT=false``
    in ``.env``; the call then returns an empty result marked ``disabled``.
    """
    if not WHISTLE_DETECT_ENABLED:
        return {
            "detector": detector,
            "whistle": False,
            "count": 0,
            "events": [],
            "disabled": WHISTLE_DISABLED_MSG,
        }

    try:
        det = registry.get_detector(detector)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown detector '{detector}'. Available: {registry.available_detectors()}",
        )

    data = await file.read()
    with _saved_upload(file, data) as tmp_path:
        try:
            result = det.detect(tmp_path)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Detection failed: {exc}")

    return {"detector": detector, **result}


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    model: str | None = Form(None),
    detector: str = Form(registry.DEFAULT_DETECTOR),
    language: str | None = Form(None),
):
    """Transcribe speech **and** detect sounds on one upload, concurrently.

    By default this runs **every** transcription model (see /models) on the
    audio, so you can compare them side by side; pass **model** to run just one.
    Each transcriber plus the detector run independently in parallel worker
    threads, and every result carries timestamps marking *when* it was detected:

    - **transcriptions[name].segments[].start/end** — when each phrase was spoken.
    - **whistle.events[].start/end** — when each whistle blow occurred.

    Fields: **file** (audio), **model** (optional; one of /models — omit to run
    all), **detector** (see /detectors), **language** (optional hint). If any
    side errors, the others still return and the failing side reports an
    ``error``.
    """
    # No model given -> run them all; otherwise run just the requested one.
    model_names = [model] if model else registry.available_models()

    transcribers = {}
    for name in model_names:
        try:
            transcribers[name] = registry.get_transcriber(name)
        except KeyError:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown model '{name}'. Available: {registry.available_models()}",
            )

    # Whistle detection is opt-out per endpoint via .env (WHISTLE_ANALYZE=false).
    # When disabled, the detector is never resolved or run.
    det = None
    if WHISTLE_ANALYZE_ENABLED:
        try:
            det = registry.get_detector(detector)
        except KeyError:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown detector '{detector}'. Available: {registry.available_detectors()}",
            )

    disabled_whistle = {"disabled": WHISTLE_DISABLED_MSG}

    data = await file.read()
    with _saved_upload(file, data) as tmp_path:
        # Cheap VAD pass first. If the clip has no speech, skip every
        # transcription model/API (no GPU inference, no paid cloud calls) — only
        # the whistle detector runs, since a whistle is a non-speech sound.
        if speech_span(tmp_path) is None:
            if det is not None:
                whistle, w_err = await _run_safely(det.detect, tmp_path)
                whistle_out = whistle if w_err is None else {"error": w_err}
            else:
                whistle_out = disabled_whistle
            transcriptions = {
                name: {"text": "", "segments": [], "skipped": "no speech detected"}
                for name in transcribers
            }
            return {
                "models": list(transcribers),
                "detector": detector,
                "language": language,
                "transcriptions": transcriptions,
                "whistle": whistle_out,
            }

        # Speech present: every transcriber (and the detector, if enabled) are
        # kicked off together and run in parallel worker threads.
        transcribe_tasks = [
            _run_safely(t.transcribe_segments, tmp_path, language)
            for t in transcribers.values()
        ]
        if det is not None:
            results = await asyncio.gather(*transcribe_tasks, _run_safely(det.detect, tmp_path))
            *transcription_results, (whistle, w_err) = results
            whistle_out = whistle if w_err is None else {"error": w_err}
        else:
            transcription_results = await asyncio.gather(*transcribe_tasks)
            whistle_out = disabled_whistle

    transcriptions = {
        name: (res if err is None else {"error": err})
        for name, (res, err) in zip(transcribers, transcription_results)
    }

    return {
        "models": list(transcribers),
        "detector": detector,
        "language": language,
        "transcriptions": transcriptions,
        "whistle": whistle_out,
    }


@app.post("/events")
async def events(
    file: UploadFile = File(...),
    model: str = Form(registry.DEFAULT_MODEL),
    detector: str = Form(registry.DEFAULT_DETECTOR),
    language: str | None = Form(None),
):
    """Recognize game events in an audio clip as a time-ordered timeline.

    Transcribes the speech (Whisper by default; pass **model**=`cartesia`/
    `deepgram` for cloud STT) and detects whistle blows, then maps each spoken
    phrase against the regex sets in ``regx.json`` (e.g. ``stop_game_patterns``).
    The result is a single list of events **sorted by time** — both spoken
    commands and whistle blows — each tagged with the timestamp of when it
    occurred. For audio "stop the game" → 🔊 → "start the game" you get::

        [ {"event": "stop_game",  "label": "Stop game",  "start": ...},
          {"event": "whistle",    "label": "Whistle detected", "start": ...},
          {"event": "start_game", "label": "Start game", "start": ...} ]

    Each event carries both clip-relative timestamps (**start**/**end**, seconds
    from the start of the clip — unchanged) **and** real-world absolute
    timestamps (**absolute_start**/**absolute_end**, ISO 8601 in the configured
    ``DEFAULT_TIMEZONE``, e.g. ``...+05:30``, or ``...Z`` for UTC). The absolute
    times anchor the clip via **timestamp_source**, one of:
    ``recording_metadata`` (the upload's recorded-at tag), ``creation_metadata``
    (its file-creation tag), or ``upload_time_estimate``
    (``request_received_time - media_duration`` when no metadata exists).

    Fields: **file** (audio), **model** (optional; one of /models),
    **detector** (see /detectors), **language** (optional hint). New event types
    are added by editing ``regx.json`` — no code change needed.
    """
    try:
        transcriber = registry.get_transcriber(model)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model '{model}'. Available: {registry.available_models()}",
        )

    # Whistle detection is opt-out per endpoint via .env (WHISTLE_EVENTS=false).
    # When disabled, no whistle events are merged into the timeline.
    det = None
    if WHISTLE_EVENTS_ENABLED:
        try:
            det = registry.get_detector(detector)
        except KeyError:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown detector '{detector}'. Available: {registry.available_detectors()}",
            )

    # Stamp when the request arrived — the basis for the upload-time estimate if
    # the upload carries no recording/creation metadata of its own. Captured in
    # the configured DEFAULT_TIMEZONE (UTC by default; see clip_timing).
    request_received_time = datetime.now(default_timezone())

    data = await file.read()
    with _saved_upload(file, data) as tmp_path:
        # Cheap VAD pass first: if there's no speech, skip transcription (no GPU
        # inference, no paid cloud call) but still run whistle detection — a
        # whistle is a non-speech sound, so it isn't gated.
        if speech_span(tmp_path) is None:
            seg_result, seg_err = {"text": "", "segments": []}, None
            if det is not None:
                whistle, w_err = await _run_safely(det.detect, tmp_path)
            else:
                whistle, w_err = None, None
        elif det is not None:
            # Speech present: transcription and whistle detection run in parallel.
            (seg_result, seg_err), (whistle, w_err) = await asyncio.gather(
                _run_safely(transcriber.transcribe_segments, tmp_path, language),
                _run_safely(det.detect, tmp_path),
            )
        else:
            # Whistle detection disabled — transcription only.
            seg_result, seg_err = await _run_safely(
                transcriber.transcribe_segments, tmp_path, language
            )
            whistle, w_err = None, None

        # Anchor the clip on a real-world clock while the temp file still exists
        # (ffprobe reads its metadata). Resolved here, applied to the timeline below.
        clip_start, timestamp_source = await asyncio.to_thread(
            resolve_clip_start, tmp_path, request_received_time
        )

    segments = (seg_result or {}).get("segments", []) if seg_err is None else []
    words = (seg_result or {}).get("words") if seg_err is None else None
    # Whisper's per-region segments can split a command across a boundary, so it
    # also returns per-word timings: commands are matched on the intact transcript
    # and timed from the matched words. The cloud models (Cartesia/Deepgram)
    # already return tight per-phrase segments from real word timestamps and need
    # neither word-level matching nor interpolation.
    interpolate = model.startswith("whisper")
    timeline = build_timeline(
        segments,
        whistle if w_err is None else None,
        interpolate=interpolate,
        words=words,
    )
    # Add real-world absolute_start/absolute_end (+ timestamp_source) alongside
    # the existing relative start/end — clients using only relative times are
    # unaffected.
    annotate_absolute(timeline, clip_start, timestamp_source)

    return {
        "model": model,
        "detector": detector,
        "language": language,
        "events": timeline,
        "transcript": (seg_result or {}).get("text", "") if seg_err is None else "",
        "transcription_error": seg_err,
        "whistle_error": w_err,
    }


@app.websocket("/events/live")
async def events_live(websocket: WebSocket):
    """Live, near-real-time ``/events`` over a WebSocket.

    The client streams microphone audio and receives recognized events as they
    happen, using the **same** command/whistle detection pipeline as ``POST
    /events`` (regx.json + build_timeline). See ``transcription/live.py``.

    Protocol — the client sends:
      * an optional opening **text** frame ``{"type":"start", "model":...,
        "language":...}`` to pick the streaming model (see GET /models) and a
        language hint. Sent before audio; omit to accept the defaults.
      * **binary** frames of 16 kHz, mono, 16-bit little-endian PCM audio.
      * an optional ``{"type":"stop"}`` text frame to flush and close cleanly.

    The server sends back **text** frames, each a JSON object with a ``type``:
      * ``{"type":"ready", ...}``       — session created, audio accepted now.
      * ``{"type":"transcript", ...}``  — an utterance's text (for visibility).
      * ``{"type":"event", ...}``       — one recognized event, identical in shape
        to a ``/events`` item (``event``/``start``/``end`` + ``absolute_*``);
        ``start``/``end`` are seconds from the **start of the session**.
      * ``{"type":"error", ...}``       — a non-fatal per-stage failure.

    This handler is intentionally thin — transport only. All buffering, VAD,
    endpointing, transcription and event generation live in ``LiveEventSession``.
    """
    await websocket.accept()

    # One websocket, two worker tasks emitting concurrently — serialize sends so
    # frames never interleave.
    send_lock = asyncio.Lock()

    async def emit(message: dict) -> None:
        async with send_lock:
            try:
                await websocket.send_json(message)
            except Exception:  # noqa: BLE001 — peer gone mid-send; stop loop handles it
                pass

    # When the stream connected — the basis for absolute event timestamps if the
    # client doesn't supply its own start time. Captured in DEFAULT_TIMEZONE,
    # exactly like /events stamps request_received_time.
    request_received_time = datetime.now(default_timezone())

    session: LiveEventSession | None = None

    async def ensure_session(
        model: str, language: str | None, started_at: str | None
    ) -> LiveEventSession | None:
        try:
            transcriber = get_streaming_transcriber(model)
        except KeyError:
            await emit(
                {
                    "type": "error",
                    "stage": "start",
                    "detail": f"Unknown streaming model '{model}'.",
                }
            )
            return None
        # Whistle detection is opt-out for the live stream via .env
        # (WHISTLE_LIVE=false); a None detector tells the session to skip it.
        detector = (
            registry.get_detector(registry.DEFAULT_DETECTOR)
            if WHISTLE_LIVE_ENABLED
            else None
        )
        # Anchor the session clock the same way /events anchors a clip: a
        # client-supplied start time acts as recording metadata; otherwise fall
        # back to the connect time in the configured timezone.
        session_start, source = resolve_stream_start(started_at, request_received_time)
        sess = LiveEventSession(
            transcriber,
            detector,
            emit,
            language=language,
            session_start=session_start,
            timestamp_source=source,
        )
        await sess.start()
        await emit(
            {
                "type": "ready",
                "model": model,
                "language": language,
                "timestamp_source": source,
            }
        )
        return sess

    model = DEFAULT_STREAMING_MODEL
    language = None
    started_at: str | None = None
    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break

            data = msg.get("bytes")
            if data is not None:
                # Lazily create the session on first audio if no start frame came.
                if session is None:
                    session = await ensure_session(model, language, started_at)
                    if session is None:
                        break
                session.feed(data)
                continue

            text = msg.get("text")
            if text is None:
                continue
            # Control frame.
            try:
                ctrl = json.loads(text)
            except (ValueError, TypeError):
                continue
            kind = ctrl.get("type")
            if kind == "start":
                model = ctrl.get("model") or model
                language = ctrl.get("language", language)
                # Optional client-supplied recording start (ISO 8601) — the live
                # analogue of /events recording metadata.
                started_at = ctrl.get("started_at", started_at)
                if session is None:
                    session = await ensure_session(model, language, started_at)
                    if session is None:
                        break
            elif kind == "stop":
                break
    except WebSocketDisconnect:
        pass
    finally:
        if session is not None:
            await session.stop()
        try:
            await websocket.close()
        except Exception:  # noqa: BLE001 — already closed
            pass


if __name__ == "__main__":
    # Run the API directly: `python main.py` serves on http://localhost:8000
    import uvicorn

    uvicorn.run("main:app", host=HOST, port=PORT, reload=True)
