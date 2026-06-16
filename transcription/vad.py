import librosa
import numpy as np
import torch

# Neural voice-activity detection via Silero VAD: find *when there is speech*
# versus non-speech. Unlike the old energy-based split (librosa.effects.split),
# Silero actually models speech, so loud *non-speech* — crowd noise, a referee
# whistle, ball thuds — is correctly treated as silence instead of being mistaken
# for speech because it happens to be loud. Runs on a tiny bundled model: no
# network, no GPU required, fully offline.
#
# Two roles in this app, both flowing through the functions below:
#   * whisper.py uses speech_intervals() to bound its segment timestamps.
#   * main.py uses speech_span() as the gate that decides whether audio is handed
#     to the transcription models / cloud APIs at all (skip-if-silent).

# Silero is trained for 16 kHz (or 8 kHz) mono audio.
TARGET_SR = 16000

# The model is loaded lazily and cached — first call pays the load cost, the
# rest reuse it (the API may run many clips through the same process).
_model = None


def _get_model():
    global _model
    if _model is None:
        from silero_vad import load_silero_vad

        _model = load_silero_vad()
    return _model


def speech_intervals(
    audio_path: str, sr: int = TARGET_SR, threshold: float = 0.5
) -> list[tuple[float, float]]:
    """Return ``(start, end)`` seconds for each detected speech interval.

    Silero scores each ~32 ms window for speech probability and merges the runs
    that clear ``threshold`` into intervals. A lower ``threshold`` is more
    permissive (catches quiet/low speech); a higher one is stricter.
    """
    y, _sr = librosa.load(audio_path, sr=sr, mono=True)
    if y.size == 0:
        return []
    wav = torch.from_numpy(y.astype(np.float32))

    from silero_vad import get_speech_timestamps

    intervals = get_speech_timestamps(
        wav,
        _get_model(),
        threshold=threshold,
        sampling_rate=sr,
        return_seconds=True,
    )
    return [(round(seg["start"], 3), round(seg["end"], 3)) for seg in intervals]


def speech_span(
    audio_path: str, sr: int = TARGET_SR, threshold: float = 0.5
) -> tuple[float, float] | None:
    """Overall ``(onset, offset)`` of speech, or ``None`` if the clip is silent.

    This is the first interval's start and the last interval's end — the window
    outside of which there is no speech at all. ``None`` is the signal main.py
    uses to skip the model/API entirely.
    """
    intervals = speech_intervals(audio_path, sr=sr, threshold=threshold)
    if not intervals:
        return None
    return intervals[0][0], intervals[-1][1]
