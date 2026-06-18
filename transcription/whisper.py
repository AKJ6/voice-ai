import os

import torch

from .base import Transcriber
from .vad import speech_intervals

# Whisper's input is 16 kHz mono; a single decode tops out at its 30 s receptive
# field, so any speech region longer than this is sub-split before decoding.
TARGET_SR = 16000
CHUNK_SECONDS = 30
# Context padding (seconds) added on each side of a VAD region before decoding.
# whisper-tiny clips the first phoneme / hallucinates on a bare isolated span
# ("top of the game" instead of "stop the game"); a little surrounding audio
# fixes that. The padding is decode-only — segment timestamps stay the exact VAD
# bounds — so as long as it stays smaller than the inter-phrase gaps it never
# pulls a neighbouring word into the wrong region.
PAD_SECONDS = 0.3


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


def _assign_words_to_regions(
    lengths: list[int], speech: list[tuple[float, float]]
) -> list[tuple[tuple[float, float], list[int]]]:
    """Assign word indices to VAD speech regions by char count, weighted by each
    region's duration.

    Whisper gives one text blob per window with **no word timings** (we don't ask
    for them — see ``transcribe_segments``), but VAD tells us *which* sub-spans of
    the window actually hold speech. A region twice as long holds ~twice the
    characters, and longer words take proportionally longer to say than short
    ones, so we walk the words filling each region's character budget.

    Returns ``[((start, end), [word_idx, ...]), ...]`` — the shared core behind
    both per-region segments (:func:`_segments_for_window`) and per-word timings
    (:func:`_word_timings`), so the two never drift apart.
    """
    n = len(lengths)
    if not n or not speech:
        return []
    # One speech region: every word belongs to it, use its exact bounds.
    if len(speech) == 1:
        return [(speech[0], list(range(n)))]

    total_chars = sum(lengths) or 1
    durations = [e - s for s, e in speech]
    total_speech = sum(durations) or 1.0

    groups: list[tuple[tuple[float, float], list[int]]] = []
    wi = 0  # index of the next unassigned word
    chars_so_far = 0
    char_budget = 0.0  # cumulative chars that *should* be consumed by now
    for idx, (s, e) in enumerate(speech):
        char_budget += total_chars * durations[idx] / total_speech
        last = idx == len(speech) - 1
        members: list[int] = []
        # Pull words until this region's character budget is met (decided by the
        # word's midpoint, to avoid biasing every boundary word into one region);
        # the final region sweeps up whatever words remain.
        while wi < n and (last or chars_so_far + lengths[wi] / 2.0 <= char_budget):
            members.append(wi)
            chars_so_far += lengths[wi]
            wi += 1
        if members:
            groups.append(((s, e), members))
    return groups


def _segments_for_window(text: str, speech: list[tuple[float, float]]) -> list[dict]:
    """Spread a 30 s window's transcript across its VAD speech regions.

    Rather than tagging the whole window with one coarse ``start``/``end``, hand
    each speech region its own segment (words assigned by
    :func:`_assign_words_to_regions`). The resulting per-region start/end are
    ESTIMATES, not measured word times; a window with a single speech region just
    uses that region's exact bounds.
    """
    words = text.split()
    if not words or not speech:
        return []
    # One speech region: no interpolation needed, use its exact (raw) text.
    if len(speech) == 1:
        s, e = speech[0]
        return [{"start": round(s, 3), "end": round(e, 3), "text": text}]

    lengths = [len(w) for w in words]
    segments: list[dict] = []
    for (s, e), members in _assign_words_to_regions(lengths, speech):
        chunk = [words[i] for i in members]
        segments.append(
            {"start": round(s, 3), "end": round(e, 3), "text": " ".join(chunk)}
        )
    return segments


def _decode_units(
    intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """VAD regions as decode units, sub-splitting any longer than the 30 s window.

    Each unit is decoded on its own so its words land on the right region. A
    region longer than Whisper's receptive field is cut into equal sub-spans
    (continuous speech with no pause to split on — we fall back to even time
    slicing there, the only place the old char-budget estimate still applies).
    """
    units: list[tuple[float, float]] = []
    for s, e in intervals:
        dur = e - s
        if dur <= CHUNK_SECONDS:
            units.append((s, e))
            continue
        n = int(dur // CHUNK_SECONDS) + 1
        step = dur / n
        for i in range(n):
            units.append((s + i * step, e if i == n - 1 else s + (i + 1) * step))
    return units


def _word_timings(text: str, speech: list[tuple[float, float]]) -> list[dict]:
    """Per-word ``{text, start, end}`` ESTIMATES for one window's transcript.

    Same word→region assignment as :func:`_segments_for_window`, but emits one
    entry per *word* — timed within its region by character position — instead of
    one segment per region. Command matching runs on the intact text and maps a
    match back onto these words, so a command is never lost to a segment boundary
    while its timestamp still respects the pauses between speech regions.
    """
    words = text.split()
    if not words or not speech:
        return []
    lengths = [len(w) for w in words]

    timed: list[dict] = []
    for (s, e), members in _assign_words_to_regions(lengths, speech):
        region_chars = sum(lengths[i] for i in members) or 1
        seconds_per_char = (e - s) / region_chars
        cum = 0
        for i in members:
            w_start = s + cum * seconds_per_char
            cum += lengths[i]
            w_end = s + cum * seconds_per_char
            timed.append(
                {
                    "text": words[i],
                    "start": round(w_start, 3),
                    "end": round(w_end, 3),
                }
            )
    return timed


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
        words like "applause"/"snorkey" and loops — and even when it behaves its
        word spans are loose (e.g. "stop the game" as 6.4–9.7 s where VAD pins it
        to 7.5–8.6). VAD owns all the timing; Whisper's only job is the words.

        So: VAD splits the audio into speech regions, and we decode **each region
        on its own** (padded by ``PAD_SECONDS`` for context — see there). The
        region's exact VAD bounds become its segment's start/end, and because the
        region was decoded in isolation its words are guaranteed to belong to it —
        no cross-region word leakage, which is what previously mis-timed commands
        (a whole-window decode + char-budget split would assign "stop" to the
        preceding region when that region was spoken slower than average).

        Per-region segments power the /analyze "when each phrase was spoken" view;
        per-word timings (char-weighted *within* the region, see
        ``_word_timings``) let command matching run on the intact transcript while
        keeping tight timestamps. Silent gaps are never handed to Whisper, so
        there's nothing for it to hallucinate on.
        """
        self.load()

        import librosa

        generate_kwargs = self._generate_kwargs(language)

        # Decode at the model's native 16 kHz, mono.
        audio, _ = librosa.load(audio_path, sr=TARGET_SR, mono=True)
        # Speech regions (start, end in seconds) — these become the timestamps.
        intervals = speech_intervals(audio_path, sr=TARGET_SR)

        segments = []
        words = []
        for s, e in _decode_units(intervals):
            # Pad for context, but keep the segment's bounds at the true VAD span.
            a = max(0, int((s - PAD_SECONDS) * TARGET_SR))
            b = min(len(audio), int((e + PAD_SECONDS) * TARGET_SR))
            if b <= a:
                continue

            text = self._pipe(
                audio[a:b], generate_kwargs=generate_kwargs
            )["text"].strip()
            if not text:
                continue

            region = [(s, e)]
            segments.extend(_segments_for_window(text, region))
            words.extend(_word_timings(text, region))

        full_text = " ".join(seg["text"] for seg in segments)
        return {"text": full_text, "segments": segments, "words": words}
