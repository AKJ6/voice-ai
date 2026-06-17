import os

import torch

from .base import Transcriber
from .vad import speech_intervals

# Whisper's input is 16 kHz mono; we decode in 30 s windows (its receptive field).
TARGET_SR = 16000
CHUNK_SECONDS = 30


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


def _segments_for_window(text: str, speech: list[tuple[float, float]]) -> list[dict]:
    """Spread a 30 s window's transcript across its VAD speech regions.

    Whisper gives one text blob per window with **no word timings** (we don't ask
    for them — see ``transcribe_segments``), but VAD tells us *which* sub-spans of
    the window actually hold speech. Rather than tagging the whole window with one
    coarse ``start``/``end``, we hand each speech region its own segment and
    distribute the words across regions by **character count, weighted by each
    region's duration** (a region twice as long holds ~twice the characters, and
    longer words take proportionally longer to say than short ones).

    The resulting per-region start/end are ESTIMATES, not measured word times; a
    window with a single speech region just uses that region's exact bounds. Real
    word timestamps (e.g. Faster-Whisper ``word_timestamps=True``) would replace
    this entirely.
    """
    words = text.split()
    if not words or not speech:
        return []
    # One speech region: no interpolation needed, use its exact bounds.
    if len(speech) == 1:
        s, e = speech[0]
        return [{"start": round(s, 3), "end": round(e, 3), "text": text}]

    lengths = [len(w) for w in words]
    total_chars = sum(lengths)
    durations = [e - s for s, e in speech]
    total_speech = sum(durations) or 1.0

    segments: list[dict] = []
    wi = 0  # index of the next unassigned word
    chars_so_far = 0
    char_budget = 0.0  # cumulative chars that *should* be consumed by now
    for idx, (s, e) in enumerate(speech):
        char_budget += total_chars * durations[idx] / total_speech
        last = idx == len(speech) - 1
        chunk = []
        # Pull words until this region's character budget is met (decided by the
        # word's midpoint, to avoid biasing every boundary word into one region);
        # the final region sweeps up whatever words remain.
        while wi < len(words) and (
            last or chars_so_far + lengths[wi] / 2.0 <= char_budget
        ):
            chunk.append(words[wi])
            chars_so_far += lengths[wi]
            wi += 1
        if chunk:
            segments.append(
                {"start": round(s, 3), "end": round(e, 3), "text": " ".join(chunk)}
            )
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

    def _generate_kwargs(self, language: str | None) -> dict:
        """Decoding options shared by both transcribe paths.

        ``no_repeat_ngram_size`` guards against whisper-tiny's tendency to loop
        on repetitive/noisy audio ("so stop, so stop, so stop…"). Forbidding any
        3-gram from repeating breaks the loop without affecting normal speech.
        """
        generate_kwargs = {"task": "transcribe", "no_repeat_ngram_size": 3}
        if language:
            generate_kwargs["language"] = language
        return generate_kwargs

    def transcribe(self, audio_path: str, language: str | None = None) -> str:
        self.load()

        generate_kwargs = self._generate_kwargs(language)

        result = self._pipe(
            audio_path,
            generate_kwargs=generate_kwargs,
            chunk_length_s=self.chunk_length_s,
            batch_size=self.batch_size,
        )
        return result["text"].strip()

    def transcribe_segments(self, audio_path: str, language: str | None = None) -> dict:
        """Transcribe with timestamps, but let **VAD** own all the timing.

        We deliberately do *not* ask Whisper for timestamps. Requesting them
        (``return_timestamps``) makes whisper-tiny hallucinate badly — it invents
        words like "applause"/"snorkey" and loops — because it has to interleave
        timestamp tokens with the text. Whisper's only job here is the words.

        So instead: walk the audio in 30 s windows, transcribe each window for
        clean text (exactly the no-timestamp decode that wisper-test.py uses),
        and take the segment start/end from the VAD speech regions that fall
        inside that window. Silent windows have no speech regions, so they are
        skipped entirely (no audio handed to Whisper, nothing to hallucinate on).

        Each window's text is then split across its speech regions — one segment
        per region, words distributed by character-weighted interpolation (see
        ``_segments_for_window``) — so the timestamps are per-region rather than
        one coarse window-wide span. These per-region times are ESTIMATES (Whisper
        gives no word timings); they're still coarser than real word-level
        timestamps. We decode the *whole* window rather than each tiny VAD
        interval on purpose: whisper-tiny needs the surrounding context — fed an
        isolated 1 s clip it hallucinates ("Thank you.", "It's so cold.").
        """
        self.load()

        import numpy as np
        import librosa

        generate_kwargs = self._generate_kwargs(language)

        # Decode at the model's native 16 kHz, mono.
        audio, _ = librosa.load(audio_path, sr=TARGET_SR, mono=True)
        # Speech regions (start, end in seconds) — these become the timestamps.
        intervals = speech_intervals(audio_path, sr=TARGET_SR)

        window = CHUNK_SECONDS * TARGET_SR
        segments = []
        for start in range(0, len(audio), window):
            end = min(start + window, len(audio))
            win_start, win_end = start / TARGET_SR, end / TARGET_SR

            # Speech regions overlapping this window, clipped to its bounds.
            speech = [
                (max(s, win_start), min(e, win_end))
                for s, e in intervals
                if e > win_start and s < win_end
            ]
            if not speech:
                continue  # silent window — skip, don't let Whisper hallucinate

            text = self._pipe(
                audio[start:end], generate_kwargs=generate_kwargs
            )["text"].strip()
            if not text:
                continue

            # Split the window across its speech regions for tighter (estimated)
            # per-region timestamps instead of one coarse window-wide span.
            segments.extend(_segments_for_window(text, speech))

        full_text = " ".join(seg["text"] for seg in segments)
        return {"text": full_text, "segments": segments}
