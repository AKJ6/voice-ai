import librosa

# Energy-based voice-activity detection: find *when there is audio activity*
# (speech) versus silence. Pure signal processing — no model weights, no GPU,
# fully offline — matching the whistle detector's approach.
#
# Whisper predicts its own word timestamps from attention, and on small models
# those drift at the edges (the first word gets pinned to 0.0 because the leading
# silence isn't trimmed; the last word overshoots past the real audio). VAD knows
# where speech actually starts and ends, so we use it to bound those word times.


def speech_intervals(
    audio_path: str, sr: int = 16000, top_db: float = 30#decrease val if speach is quite or voice is low
) -> list[tuple[float, float]]:
    """Return ``(start, end)`` seconds for each non-silent (speech) interval.

    ``librosa.effects.split`` segments the signal wherever the energy drops more
    than ``top_db`` below the clip's peak — i.e. the gaps of silence. A smaller
    ``top_db`` trims more aggressively (treats quieter audio as silence).
    """
    y, _sr = librosa.load(audio_path, sr=sr, mono=True)
    if y.size == 0:
        return []
    intervals = librosa.effects.split(y, top_db=top_db)  # sample indices
    return [(int(start) / sr, int(end) / sr) for start, end in intervals]


def speech_span(
    audio_path: str, sr: int = 16000, top_db: float = 60.0#decrease val if speach is quite or voice is low
) -> tuple[float, float] | None:
    """Overall ``(onset, offset)`` of speech, or ``None`` if the clip is silent.

    This is the first interval's start and the last interval's end — the window
    outside of which there is no audio activity at all.
    """
    intervals = speech_intervals(audio_path, sr=sr, top_db=top_db)
    if not intervals:
        return None
    return intervals[0][0], intervals[-1][1]
