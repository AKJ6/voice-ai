import numpy as np


class WhistleDetector:
    """Detects a referee / basketball whistle by its acoustic signature.

    A whistle is a *loud, sustained, narrow-band tone* — typically a strong
    pitch in the 2-5 kHz range. Speech, crowd noise and bouncing balls are
    broadband, so their energy is spread across many frequencies. We look for
    frames whose spectral energy is sharply concentrated at a single peak
    inside the whistle band, and report a hit when enough such frames occur
    back-to-back.

    This is pure signal processing: no model weights, no GPU, fully offline.
    Every threshold below is a constructor argument so it can be tuned for a
    specific whistle / recording setup.
    """

    def __init__(
        self,
        low_hz: float = 2000.0,
        high_hz: float = 5000.0,
        sample_rate: int = 22050,
        min_duration_s: float = 0.12,
        peak_to_floor: float = 8.0,
        dominance: float = 0.5,
    ):
        # Frequency band a whistle's fundamental is expected to fall in.
        self.low_hz = low_hz
        self.high_hz = high_hz
        # Audio is resampled to this rate before analysis.
        self.sample_rate = sample_rate
        # A whistle must sustain at least this long (seconds) to count.
        self.min_duration_s = min_duration_s
        # The in-band peak must stand at least this many times above the
        # frame's noise floor (median bin). A pure tone towers over the
        # floor; broadband noise/speech does not. Robust to crowd noise.
        self.peak_to_floor = peak_to_floor
        # The in-band peak must be at least this fraction of the frame's
        # overall loudest bin (i.e. the whistle dominates the frame).
        self.dominance = dominance

    def load(self) -> None:
        """Nothing to load — kept for interface symmetry with Transcriber."""
        return

    def detect(self, audio_path: str) -> dict:
        import librosa

        y, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        return self.detect_array(y, sr)

    def detect_array(self, y, sr: int) -> dict:
        """Detect whistles in an in-memory mono float32 array sampled at ``sr``.

        The file-based :meth:`detect` is a thin wrapper that loads+resamples then
        defers here. The live pipeline calls this directly on the continuous audio
        stream (16 kHz), avoiding a temp-file round-trip per chunk. The whistle
        band (2-5 kHz) sits well under the 16 kHz Nyquist, so no resample to
        ``self.sample_rate`` is needed — the analysis is driven by the passed
        ``sr``.
        """
        import librosa

        y = np.asarray(y, dtype=np.float32)
        if y.size == 0:
            return {"whistle": False, "count": 0, "events": []}

        n_fft = 2048
        hop = 512
        spec = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))  # (freq, frame)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

        band = (freqs >= self.low_hz) & (freqs <= self.high_hz)
        band_spec = spec[band, :]
        if band_spec.size == 0:
            return {"whistle": False, "count": 0, "events": []}

        noise_floor = np.median(spec, axis=0) + 1e-12    # per-frame noise floor
        peak_in_band = band_spec.max(axis=0)             # loudest bin in whistle band
        global_peak = spec.max(axis=0) + 1e-12           # loudest bin overall

        # A whistle frame: an in-band peak that towers over the noise floor
        # *and* dominates the whole frame.
        is_tonal = peak_in_band >= self.peak_to_floor * noise_floor
        is_band_dominant = peak_in_band >= self.dominance * global_peak

        whistle_frames = is_tonal & is_band_dominant

        # Each back-to-back run of whistle frames is one whistle "blow". We turn
        # every run long enough to clear min_duration_s into a timestamped event.
        frame_dur = hop / sr
        events = []
        for start_frame, end_frame in self._runs(whistle_frames):
            duration = (end_frame - start_frame) * frame_dur
            if duration < self.min_duration_s:
                continue
            events.append(
                {
                    "start": round(start_frame * frame_dur, 3),
                    "end": round(end_frame * frame_dur, 3),
                    "duration": round(float(duration), 3),
                    # 0.5 at the detection threshold, ramping to 1.0 at twice it.
                    "confidence": round(
                        float(np.clip(duration / (2.0 * self.min_duration_s), 0.0, 1.0)), 3
                    ),
                }
            )

        return {
            "whistle": len(events) > 0,
            "count": len(events),
            "events": events,
        }

    @staticmethod
    def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
        """Return (start, end) frame indices for each run of True values.

        ``end`` is exclusive (the first frame after the run ends).
        """
        runs: list[tuple[int, int]] = []
        start = None
        for i, flag in enumerate(mask):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                runs.append((start, i))
                start = None
        if start is not None:
            runs.append((start, len(mask)))
        return runs
