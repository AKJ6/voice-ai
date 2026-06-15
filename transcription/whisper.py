import os

import torch

from .base import Transcriber
from .segments import group_into_phrases
from .vad import speech_span


def _resolve_device(device: str | None) -> str:
    """Pick the torch device for Whisper.

    Precedence: explicit ``device`` arg, then the ``WHISPER_DEVICE`` env var,
    then auto-detect. Accepts ``auto`` / ``cpu`` / ``gpu`` / ``cuda`` /
    ``cuda:N``. A GPU request with no CUDA available warns and falls back to CPU.
    """
    choice = (device or os.environ.get("WHISPER_DEVICE") or "auto").strip().lower()
    if choice in ("auto", ""):
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if choice in ("cpu", "-1"):
        return "cpu"
    if choice in ("gpu", "cuda"):
        choice = "cuda:0"
    if choice.startswith("cuda") and not torch.cuda.is_available():
        print(f"[whisper] requested '{choice}' but no CUDA available; using CPU")
        return "cpu"
    return choice


def _clamp_to_speech(
    segments: list[dict], span: tuple[float, float] | None
) -> list[dict]:
    """Bound each word's start/end to the VAD speech window ``[onset, offset]``.

    Whisper-tiny pins the first word to 0.0 (leading silence isn't trimmed) and
    overshoots the last word past the real audio. VAD knows where speech actually
    is, so we clip every word time into that window — the first word can't begin
    before the onset, nothing can run past the offset — while leaving the
    (roughly correct) interior boundaries untouched.
    """
    if not span:
        return segments
    onset, offset = span
    for seg in segments:
        start, end = seg.get("start"), seg.get("end")
        if start is not None:
            seg["start"] = round(min(max(start, onset), offset), 3)
        if end is not None:
            seg["end"] = round(min(max(end, onset), offset), 3)
        # A clamp can collapse a garbage word to zero width; keep end >= start.
        if seg.get("start") is not None and seg.get("end") is not None:
            seg["end"] = max(seg["end"], seg["start"])
    return segments


class WhisperTranscriber(Transcriber):
    """HuggingFace Whisper model loaded via the transformers ASR pipeline."""

    def __init__(
        self,
        model_path: str,
        chunk_length_s: int = 30,
        batch_size: int = 8,
        device: str | None = None,
    ):
        self.model_path = model_path
        # Device switch: None -> WHISPER_DEVICE env var -> auto-detect. Pass
        # "cpu" or "cuda"/"cuda:0" to force one. Resolved lazily in load().
        self.device = device
        # Whisper's receptive field is 30 s. Handing it a longer clip in one shot
        # triggers sequential long-form decoding, which on a tiny model loops and
        # hallucinates (endless repeated phrases). Instead we make the pipeline
        # split the audio into ~30 s windows and transcribe each independently —
        # the batch-API equivalent of the 30 s queue in wisper-test.py.
        self.chunk_length_s = chunk_length_s
        self.batch_size = batch_size
        self._pipe = None

    def load(self) -> None:
        if self._pipe is not None:
            return

        from transformers import pipeline

        device = _resolve_device(self.device)
        print(f"[whisper] loading '{self.model_path}' on {device}")
        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_path,
            device=device,
        )

    def transcribe(self, audio_path: str, language: str | None = None) -> str:
        self.load()

        generate_kwargs = {"task": "transcribe"}
        if language:
            generate_kwargs["language"] = language

        result = self._pipe(
            audio_path,
            generate_kwargs=generate_kwargs,
            chunk_length_s=self.chunk_length_s,
            batch_size=self.batch_size,
        )
        return result["text"].strip()

    def transcribe_segments(self, audio_path: str, language: str | None = None) -> dict:
        self.load()

        generate_kwargs = {"task": "transcribe"}
        if language:
            generate_kwargs["language"] = language

        # return_timestamps="word" makes the pipeline align each word to the
        # audio (via cross-attention + DTW) and emit one chunk per word, so the
        # segments match the word-level shape Cartesia/Deepgram return. Note:
        # whisper-tiny's alignment is only approximate — a larger model gives
        # tighter word times.
        result = self._pipe(
            audio_path,
            generate_kwargs=generate_kwargs,
            return_timestamps="word",
            chunk_length_s=self.chunk_length_s,
            batch_size=self.batch_size,
        )

        segments = []
        for chunk in result.get("chunks", []):
            start, end = chunk.get("timestamp") or (None, None)
            segments.append(
                {
                    "start": start,
                    "end": end,
                    "text": chunk.get("text", "").strip(),
                }
            )

        # Whisper's word times drift at the edges; bound them to where VAD says
        # there is actually speech so the first word doesn't start at 0.0.
        segments = _clamp_to_speech(segments, speech_span(audio_path))

        # Merge the per-word segments into phrase-level ones (split on pauses).
        segments = group_into_phrases(segments)

        return {"text": result["text"].strip(), "segments": segments}
