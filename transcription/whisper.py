import torch

from .base import Transcriber
from .vad import speech_span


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

    def __init__(self, model_path: str):
        self.model_path = model_path
        self._pipe = None

    def load(self) -> None:
        if self._pipe is not None:
            return

        from transformers import pipeline

        device = "cuda:0" if torch.cuda.is_available() else -1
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

        result = self._pipe(audio_path, generate_kwargs=generate_kwargs)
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

        return {"text": result["text"].strip(), "segments": segments}
