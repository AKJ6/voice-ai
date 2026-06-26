"""``LiveEventSession`` — the live, near-real-time counterpart of ``/events``.

This is the only genuinely new logic in the live pipeline. Everything downstream
of "we have a finalized utterance" is the *existing* ``/events`` flow, reused
unchanged:

    transcript -> build_timeline() -> regex match (regx.json) -> events

so ``/events`` and ``/events/live`` always agree on what counts as an event.

Responsibilities are deliberately separated (design point 2): the WebSocket
handler does transport only (receive frames, forward, send), while *all* session
state lives here. The session is also transport-agnostic — it never touches a
socket; it calls an ``emit`` coroutine the caller supplies.

Pipeline inside the session::

        incoming PCM frames (16 kHz mono)
                  │  feed()  (light, synchronous)
        ┌─────────┴───────────┐
        │                     │
    Silero VAD            Whistle detector          ← run in PARALLEL; whistle
    (endpointing)         (continuous stream)         never gated by VAD, since
        │                     │                       whistles read as non-speech
   speech?→silence?      every ~window seconds
        │                     │
   finalize utterance    detect_array(window)
        │                     │
   transcribe_array      whistle events
        │                     │
        └──────► build_timeline() ◄──── (commands use the transcript+words;
                       │                  whistle events merged in by name)
                  dedup / cooldown
                       │
                  annotate_absolute (stream-start clock)
                       │
                     emit()

Heavy work (model decode, whistle FFT) runs in worker threads off the event loop
via ``asyncio.to_thread`` so receiving frames never blocks. The light parts —
VAD windowing and buffering — run inline in :meth:`feed`.

Latency is honest about itself (design point 9): an event for a phrase lands
roughly ``phrase_duration + silence_threshold + transcription_time`` after the
phrase begins. This is *near*-real-time; there is no partial-hypothesis
correction in V1 — correctness and stability over minimum latency.
"""

from __future__ import annotations

import asyncio
from datetime import datetime

import numpy as np
import torch

from .clip_timing import (
    SOURCE_STREAM_ESTIMATE,
    annotate_absolute,
    default_timezone,
)
from .events import build_timeline
from .vad import TARGET_SR, _get_model

# Silero v5 consumes audio in fixed 512-sample windows at 16 kHz. Frames arriving
# from the client are re-chunked to this size before being fed to the detector.
_VAD_WINDOW = 512


class LiveEventSession:
    """Stateful, single-stream live event recognizer.

    One instance per WebSocket connection. Not safe to share across connections
    (it holds a per-stream VAD state, audio buffer and clock).
    """

    def __init__(
        self,
        transcriber,
        detector,
        emit,
        *,
        sample_rate: int = TARGET_SR,
        language: str | None = None,
        silence_ms: int = 700,
        speech_pad_ms: int = 200,
        vad_threshold: float = 0.5,
        cooldown_s: float = 1.0,
        whistle_window_s: float = 1.5,
        whistle_overlap_s: float = 0.3,
        max_utterance_s: float = 28.0,
        session_start: datetime | None = None,
        timestamp_source: str = SOURCE_STREAM_ESTIMATE,
    ):
        # -- collaborators (all injected; session depends on interfaces) --------
        self.transcriber = transcriber            # StreamingTranscriber
        self.detector = detector                  # WhistleDetector (.detect_array) or None
        self._emit = emit                         # async callable(message: dict)

        # Whistle detection is optional: a None detector (set via the
        # WHISTLE_LIVE .env toggle in main.py) disables the whole whistle path —
        # no whistle buffering, no worker, no events.
        self._whistle_enabled = detector is not None

        # -- config -------------------------------------------------------------
        self.sample_rate = sample_rate
        self.language = language
        self.cooldown_s = cooldown_s
        self.max_utterance_samples = int(max_utterance_s * sample_rate)
        self.preroll_samples = int((speech_pad_ms / 1000.0 + 0.3) * sample_rate)
        self.whistle_window_samples = int(whistle_window_s * sample_rate)
        self.whistle_overlap_samples = int(whistle_overlap_s * sample_rate)
        self.timestamp_source = timestamp_source

        # Real-world anchor for absolute timestamps (design point 8 + reuse of
        # clip_timing, point 11): every event's stream-relative ``start`` is mapped
        # onto the wall clock as ``session_start + start``.
        self.session_start = session_start or datetime.now(default_timezone())

        # -- VAD endpointer -----------------------------------------------------
        from silero_vad import VADIterator

        self._vad = VADIterator(
            _get_model(),
            threshold=vad_threshold,
            sampling_rate=sample_rate,
            min_silence_duration_ms=silence_ms,
            speech_pad_ms=speech_pad_ms,
        )

        # -- audio buffers ------------------------------------------------------
        # Master rolling buffer for utterances. `_audio_offset` is the global
        # sample index of `_audio[0]`, so VAD's (global) indices map to buffer
        # positions as `global - _audio_offset`. Trimmed aggressively so it never
        # grows beyond ~one utterance plus a little pre-roll.
        self._audio = np.empty(0, dtype=np.float32)
        self._audio_offset = 0
        self._vad_residual = np.empty(0, dtype=np.float32)  # < one VAD window
        self._in_speech = False
        self._utt_start_idx = 0

        # Independent whistle buffer (design point 7): whistle detection observes
        # the continuous stream on its own cadence, never gated by VAD.
        self._whistle_pending = np.empty(0, dtype=np.float32)
        self._whistle_base = 0  # global index of `_whistle_pending[0]`

        # -- emission throttling (design point 6) -------------------------------
        # event name -> stream-time (s) it was last emitted, for cooldown.
        self._last_emit: dict[str, float] = {}

        # -- async plumbing -----------------------------------------------------
        self._utt_q: asyncio.Queue = asyncio.Queue()
        self._whistle_q: asyncio.Queue = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._closed = False

    # -- lifecycle -------------------------------------------------------------
    async def start(self) -> None:
        """Spin up the transcription and (if enabled) whistle worker tasks."""
        self._tasks = [
            asyncio.create_task(self._transcribe_worker(), name="live-transcribe"),
        ]
        if self._whistle_enabled:
            self._tasks.append(
                asyncio.create_task(self._whistle_worker(), name="live-whistle")
            )

    async def stop(self) -> None:
        """Finalize any audio still in flight, drain workers, and shut down."""
        if self._closed:
            return
        self._closed = True

        # Flush a trailing in-speech utterance and any leftover whistle audio so
        # the last phrase/blow before disconnect isn't lost.
        buffer_end = self._audio_offset + len(self._audio)
        if self._in_speech and buffer_end > self._utt_start_idx:
            self._finalize_utterance(buffer_end)
        if self._whistle_enabled and self._whistle_pending.size:
            self._enqueue_whistle(self._whistle_pending, self._whistle_base)
            self._whistle_pending = np.empty(0, dtype=np.float32)

        # Sentinel each worker so it drains its queue then exits.
        await self._utt_q.put(None)
        if self._whistle_enabled:
            await self._whistle_q.put(None)
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    # -- ingest (synchronous, light) -------------------------------------------
    def feed(self, pcm_bytes: bytes) -> None:
        """Accept a binary frame of 16-bit little-endian mono PCM from the client.

        Light and synchronous: VAD windowing + buffering only. The expensive work
        (decode, whistle FFT) is handed to worker threads via the queues, so this
        returns quickly and the receive loop keeps up with the stream.
        """
        if not pcm_bytes:
            return
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        self._ingest(samples)

    def _ingest(self, samples: np.ndarray) -> None:
        # Append to the master buffer (utterance path).
        self._audio = np.concatenate([self._audio, samples])
        # Feed the independent whistle path (only when whistle detection is on).
        if self._whistle_enabled:
            self._whistle_pending = np.concatenate([self._whistle_pending, samples])

        # Drive VAD in exact 512-sample windows; carry the remainder over.
        self._vad_residual = np.concatenate([self._vad_residual, samples])
        while len(self._vad_residual) >= _VAD_WINDOW:
            window = self._vad_residual[:_VAD_WINDOW]
            self._vad_residual = self._vad_residual[_VAD_WINDOW:]
            out = self._vad(torch.from_numpy(window), return_seconds=False)
            if out:
                if "start" in out:
                    self._on_speech_start(int(out["start"]))
                elif "end" in out:
                    self._on_speech_end(int(out["end"]))

        # Safety cap: a phrase that never pauses (or a stuck VAD) shouldn't grow
        # the buffer without bound or exceed whisper's 30 s field — force a cut.
        buffer_end = self._audio_offset + len(self._audio)
        if self._in_speech and buffer_end - self._utt_start_idx >= self.max_utterance_samples:
            self._finalize_utterance(buffer_end)
            self._utt_start_idx = buffer_end  # keep going as a fresh utterance

        # When idle, keep only a short pre-roll so a future speech onset still has
        # leading context but the buffer stays tiny.
        if not self._in_speech:
            self._trim_to(buffer_end - self.preroll_samples)

        # Emit whistle windows on their own cadence, independent of speech state.
        if self._whistle_enabled:
            self._drain_whistle_windows()

    def _on_speech_start(self, start_idx: int) -> None:
        self._in_speech = True
        # Can't start before what we still hold in the buffer.
        self._utt_start_idx = max(start_idx, self._audio_offset)

    def _on_speech_end(self, end_idx: int) -> None:
        if not self._in_speech:
            return
        self._finalize_utterance(end_idx)
        self._in_speech = False

    def _finalize_utterance(self, end_idx: int) -> None:
        """Slice [utt_start, end) out of the buffer and queue it for transcription."""
        audio = self._slice(self._utt_start_idx, end_idx)
        start_time = self._utt_start_idx / self.sample_rate
        if audio.size:
            self._utt_q.put_nowait((audio, start_time))
        self._trim_to(end_idx)

    # -- buffer helpers --------------------------------------------------------
    def _slice(self, g0: int, g1: int) -> np.ndarray:
        """Return buffer samples for global index range [g0, g1) (clamped, copied)."""
        lo = max(0, g0 - self._audio_offset)
        hi = min(len(self._audio), g1 - self._audio_offset)
        if hi <= lo:
            return np.empty(0, dtype=np.float32)
        return self._audio[lo:hi].copy()

    def _trim_to(self, global_idx: int) -> None:
        """Drop buffer samples before ``global_idx`` (never past a live utterance)."""
        if self._in_speech:
            global_idx = min(global_idx, self._utt_start_idx)
        drop = global_idx - self._audio_offset
        if drop > 0:
            self._audio = self._audio[drop:]
            self._audio_offset += drop

    def _drain_whistle_windows(self) -> None:
        """Emit fixed whistle windows (with overlap) as enough audio accumulates."""
        while len(self._whistle_pending) >= self.whistle_window_samples:
            window = self._whistle_pending[: self.whistle_window_samples]
            self._enqueue_whistle(window, self._whistle_base)
            # Advance by window minus overlap, so a whistle straddling a boundary
            # still lands wholly inside the next window (dedup handles the double).
            step = self.whistle_window_samples - self.whistle_overlap_samples
            step = max(step, 1)
            self._whistle_pending = self._whistle_pending[step:]
            self._whistle_base += step

    def _enqueue_whistle(self, window: np.ndarray, base_idx: int) -> None:
        self._whistle_q.put_nowait((window.copy(), base_idx / self.sample_rate))

    # -- workers (heavy, threaded) ---------------------------------------------
    async def _transcribe_worker(self) -> None:
        """Decode finalized utterances and emit their command events."""
        while True:
            item = await self._utt_q.get()
            if item is None:
                break
            audio, start_time = item
            try:
                result = await asyncio.to_thread(
                    self.transcriber.transcribe_array,
                    audio,
                    self.sample_rate,
                    self.language,
                )
            except Exception as exc:  # noqa: BLE001 — one bad utterance must not kill the stream
                await self._emit({"type": "error", "stage": "transcribe", "detail": str(exc)})
                continue
            await self._handle_transcript(result, start_time)

    async def _whistle_worker(self) -> None:
        """Detect whistles on continuous-stream windows and emit their events."""
        while True:
            item = await self._whistle_q.get()
            if item is None:
                break
            window, window_start = item
            try:
                result = await asyncio.to_thread(
                    self.detector.detect_array, window, self.sample_rate
                )
            except Exception as exc:  # noqa: BLE001
                await self._emit({"type": "error", "stage": "whistle", "detail": str(exc)})
                continue
            # Whistle timings are window-relative; lift onto the stream clock.
            blows = _shift(result.get("events", []), window_start)
            timeline = build_timeline([], {"events": blows})
            await self._emit_events(timeline)

    # -- event generation (reuses the /events pipeline) ------------------------
    async def _handle_transcript(self, result: dict, start_time: float) -> None:
        """Turn one utterance's transcript into stream-clock events via build_timeline."""
        text = (result.get("text") or "").strip()
        # Shift utterance-relative word/segment times onto the stream clock first,
        # so build_timeline emits events already in stream time.
        words = _shift(result.get("words"), start_time)
        segments = _shift(result.get("segments"), start_time)

        if text:
            await self._emit(
                {
                    "type": "transcript",
                    "text": text,
                    "start": round(start_time, 3),
                }
            )

        # Identical flow to /events for whisper-family models: real word timings,
        # so match commands on the intact transcript (no interpolation needed).
        timeline = build_timeline(segments, None, interpolate=False, words=words)
        await self._emit_events(timeline)

    async def _emit_events(self, timeline: list[dict]) -> None:
        """Apply cooldown, stamp absolute times, and emit each surviving event."""
        for ev in timeline:
            name = ev.get("event")
            t = ev.get("start")
            if not self._should_emit(name, t):
                continue
            annotate_absolute([ev], self.session_start, self.timestamp_source)
            await self._emit({"type": "event", **ev})

    def _should_emit(self, name: str | None, t: float | None) -> bool:
        """Cooldown gate: suppress an identical event within ``cooldown_s`` (point 6)."""
        if name is None:
            return False
        if t is None:
            return True
        last = self._last_emit.get(name)
        if last is not None and (t - last) < self.cooldown_s:
            return False
        self._last_emit[name] = t
        return True


def _shift(items, offset: float):
    """Add ``offset`` seconds to every start/end in a list of timed dicts.

    Returns a new list (originals untouched); ``None`` start/end stay ``None``.
    """
    if not items:
        return items
    shifted = []
    for it in items:
        new = dict(it)
        if new.get("start") is not None:
            new["start"] = round(new["start"] + offset, 3)
        if new.get("end") is not None:
            new["end"] = round(new["end"] + offset, 3)
        shifted.append(new)
    return shifted
