"""Faster-Whisper transcription backend (CTranslate2).

Kept deliberately **independent** of the file-based ``Transcriber`` hierarchy for
now (design point 4): that abstraction is built around ``file -> transcribe ->
result``, while the live pipeline needs ``array -> transcribe -> result``. So this
class exposes both shapes side by side —

    transcribe_file(path)            # parity with the batch transcribers
    transcribe_array(np.ndarray)     # what the live session calls

— and is wired to the live endpoint through the structural
:class:`~transcription.streaming.StreamingTranscriber` protocol (no inheritance).
If a shared hierarchy proves natural once the live path is validated, it can be
folded in then; we don't pay that abstraction up front.

Why Faster-Whisper for the live path specifically: it decodes several times
faster than the HF ``transformers`` pipeline (important for near-real-time) and
returns **real word-level timestamps** (``word_timestamps=True``) — exactly the
upgrade ``events._interpolate_timestamps`` already anticipates. Those real word
times feed ``build_timeline`` directly, so command spans are measured, not
estimated.

Output shape matches what ``events.build_timeline`` consumes:

    {"text": str,
     "segments": [{"start", "end", "text"}, ...],
     "words":    [{"start", "end", "text"}, ...]}

Model / device are configured via env (resolved lazily in :meth:`load`):
  * ``FASTER_WHISPER_MODEL``       — size name ("tiny", "base", ...) or a path to
                                     a CTranslate2 model dir. Required (set in
                                     .env, the single source of truth).
  * ``FASTER_WHISPER_DEVICE``      — "auto" (default) / "cpu" / "cuda".
  * ``FASTER_WHISPER_COMPUTE_TYPE``— e.g. "int8", "float16". Default picks per
                                     device ("float16" on CUDA, "int8" on CPU).
"""

from __future__ import annotations

import os

import numpy as np

from .segments import group_into_phrases

# Faster-Whisper expects 16 kHz mono float32 — same native rate as everything
# else in this app, so the live stream feeds it without resampling.
TARGET_SR = 16000

# The HF whisper path accepts full language names ("english"); Faster-Whisper
# (like Cartesia) wants ISO-639-1 codes ("en"). Map the common ones so the live
# endpoint takes the same ``language`` hint as the batch endpoints; anything else
# (already a code, or unknown) passes through lower-cased.
_LANGUAGE_CODES = {
    "english": "en",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "italian": "it",
    "portuguese": "pt",
    "hindi": "hi",
    "japanese": "ja",
    "korean": "ko",
    "chinese": "zh",
}


def _to_iso(language: str | None) -> str | None:
    if not language:
        return None
    key = language.strip().lower()
    return _LANGUAGE_CODES.get(key, key)


def _cuda_usable() -> bool:
    """True only if CUDA *and* the libraries CTranslate2 needs are loadable.

    ``torch.cuda.is_available()`` isn't sufficient: CTranslate2 links its own
    cuBLAS/cuDNN, which aren't always on the loader path even when torch's CUDA
    works (a missing ``libcublas.so.12`` surfaces only at decode time). Probing
    here lets ``auto`` fall back to CPU cleanly instead of failing every
    utterance — and auto-upgrade to GPU once the user installs the wheels
    (``pip install nvidia-cublas-cu12 nvidia-cudnn-cu12``).
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return False
    except Exception:  # noqa: BLE001
        return False
    import ctypes

    for lib in ("libcublas.so.12", "libcudnn.so.9"):
        try:
            ctypes.CDLL(lib)
        except OSError:
            return False
    return True


def _resolve_device() -> tuple[str, str]:
    """Pick ``(device, compute_type)`` for the CTranslate2 model.

    Faster-Whisper's device strings ("cpu"/"cuda") and ``compute_type`` differ
    from torch's, so this is separate from ``whisper._resolve_device``. ``auto``
    uses CUDA only when the CTranslate2 GPU libs are actually loadable (see
    :func:`_cuda_usable`), else CPU. ``gpu``/``cuda`` force CUDA regardless.
    Compute type defaults per device unless ``FASTER_WHISPER_COMPUTE_TYPE``
    overrides it.
    """
    choice = (os.environ.get("FASTER_WHISPER_DEVICE") or "auto").strip().lower()
    if choice in ("cuda", "cuda:0", "gpu", "-0"):
        device = "cuda"
    elif choice in ("cpu", "-1"):
        device = "cpu"
    else:
        # "auto", empty, or anything unrecognized (e.g. a typo like "autoo"):
        # auto-detect rather than silently forcing CPU.
        if choice not in ("auto", ""):
            print(
                f"[faster-whisper] unrecognized FASTER_WHISPER_DEVICE='{choice}'; "
                "using auto-detect"
            )
        device = "cuda" if _cuda_usable() else "cpu"

    compute_type = (os.environ.get("FASTER_WHISPER_COMPUTE_TYPE") or "").strip()
    if not compute_type:
        compute_type = "float16" if device == "cuda" else "int8"
    return device, compute_type


class FasterWhisperTranscriber:
    """Speech-to-text via Faster-Whisper, for both files and in-memory arrays."""

    def __init__(
        self,
        model: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
    ):
        # The model is configured in .env (FASTER_WHISPER_MODEL), mirroring how the
        # HF whisper reads `Whisper` — .env is the single source of truth. An
        # explicit `model` arg (tests, future callers) still wins. Resolved/
        # validated lazily in load() so importing this module stays cheap.
        self.model = model or os.environ.get("FASTER_WHISPER_MODEL")
        self._device = device
        self._compute_type = compute_type
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.model:
            raise RuntimeError(
                "Faster-Whisper model not configured: set 'FASTER_WHISPER_MODEL' "
                "in .env (e.g. a size name like 'base' or a CTranslate2 model dir)."
            )

        from faster_whisper import WhisperModel

        device, compute_type = _resolve_device()
        if self._device:
            device = self._device
        if self._compute_type:
            compute_type = self._compute_type

        print(
            f"[faster-whisper] loading '{self.model}' on {device} ({compute_type})"
        )
        self._model = WhisperModel(self.model, device=device, compute_type=compute_type)

    # -- core ------------------------------------------------------------------
    def _decode(self, audio, language: str | None) -> dict:
        """Run the model on a path or array and normalise to {text, segments, words}."""
        self.load()

        segments_iter, _info = self._model.transcribe(
            audio,
            language=_to_iso(language),
            task="transcribe",
            word_timestamps=True,
            # no_repeat_ngram guards the same looping/repetition the HF path guards
            # against (e.g. "so stop, so stop, ..."); see whisper._generate_kwargs.
            no_repeat_ngram_size=3,
        )

        words: list[dict] = []
        texts: list[str] = []
        # `segments_iter` is a lazy generator — iterating drives decoding.
        for seg in segments_iter:
            texts.append(seg.text)
            for w in seg.words or []:
                token = (w.word or "").strip()
                if token:
                    words.append(
                        {"start": w.start, "end": w.end, "text": token}
                    )

        text = "".join(texts).strip()
        # Group real word timings into phrase-level segments, exactly like the
        # cloud backends do (split on pauses / sentence ends). Falls back to a
        # single whole-text segment if word timings are absent.
        if words:
            segments = group_into_phrases(words)
        else:
            segments = [{"start": None, "end": None, "text": text}] if text else []

        return {"text": text, "segments": segments, "words": words}

    # -- public API ------------------------------------------------------------
    def transcribe_file(self, audio_path: str, language: str | None = None) -> dict:
        """Transcribe an audio file. Parity with the batch transcribers."""
        return self._decode(audio_path, language)

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SR,
        language: str | None = None,
    ) -> dict:
        """Transcribe an in-memory mono float32 array (the live-session path).

        ``start``/``end`` in the result are seconds relative to the start of this
        array; the caller offsets them onto the stream clock.
        """
        y = np.asarray(audio, dtype=np.float32)
        if sample_rate != TARGET_SR and y.size:
            import librosa

            y = librosa.resample(y, orig_sr=sample_rate, target_sr=TARGET_SR)
        if y.size == 0:
            return {"text": "", "segments": [], "words": []}
        return self._decode(y, language)
