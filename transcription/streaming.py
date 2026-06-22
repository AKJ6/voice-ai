"""The transcription interface the live session depends on.

The live pipeline (``LiveEventSession``) must not know *which* model turns audio
into words — only that it can hand a chunk of PCM samples to *something* and get
back a transcript with word/segment timings. That contract is captured here as a
:class:`StreamingTranscriber` ``Protocol`` so the session layer stays decoupled
from the backend:

    audio array (np.float32, mono) + sample_rate  ->  {text, segments, words}

Faster-Whisper is the first backend (see :mod:`transcription.faster_whisper`),
but a future Deepgram / Cartesia streaming client can satisfy the same protocol
without touching session management. Structural typing (``Protocol``) means a
backend just needs the method — it does **not** have to import or subclass
anything here (keeping Faster-Whisper independent of the file-based
``Transcriber`` hierarchy for now; see point 4 of the design).

The returned dict is the exact shape ``events.build_timeline`` already consumes:

    {"text": str,
     "segments": [{"start", "end", "text"}, ...],   # phrase-level
     "words":    [{"start", "end", "text"}, ...]}    # word-level (optional)

so the live path reuses the existing command-detection flow unchanged.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class StreamingTranscriber(Protocol):
    """Anything the live session can transcribe an audio array with."""

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int,
        language: str | None = None,
    ) -> dict:
        """Transcribe a mono float32 array, returning ``{text, segments, words}``.

        ``start``/``end`` in the returned segments/words are seconds **relative to
        the start of this array** (the caller offsets them onto the stream clock).
        """
        ...


# -----------------------------------------------------------------------------
# Streaming-backend registry
#
# Separate from the file-based model registry on purpose: streaming backends take
# arrays, not file paths, and need not be the same set as the batch models. The
# live endpoint resolves its transcriber through here, so swapping Faster-Whisper
# for a cloud streaming model later is a one-line change with no session edits.
# -----------------------------------------------------------------------------
def _faster_whisper() -> StreamingTranscriber:
    # Imported lazily so the heavy faster-whisper/ctranslate2 stack only loads
    # when the live endpoint is actually used.
    from .faster_whisper import FasterWhisperTranscriber

    return FasterWhisperTranscriber()


_FACTORIES = {
    "faster-whisper": _faster_whisper,
}

_instances: dict[str, StreamingTranscriber] = {}

DEFAULT_STREAMING_MODEL = "faster-whisper"


def available_streaming_models() -> list[str]:
    return sorted(_FACTORIES.keys())


def get_streaming_transcriber(name: str) -> StreamingTranscriber:
    """Return the (cached) streaming transcriber registered under ``name``."""
    if name not in _FACTORIES:
        raise KeyError(name)
    if name not in _instances:
        _instances[name] = _FACTORIES[name]()
    return _instances[name]
