from abc import ABC, abstractmethod


class Transcriber(ABC):
    """Common interface every speech-to-text model must implement.

    To add a new model, create a subclass and register it in registry.py.
    """

    @abstractmethod
    def load(self) -> None:
        """Load weights into memory. Called lazily on first use."""

    @abstractmethod
    def transcribe(self, audio_path: str, language: str | None = None) -> str:
        """Return the transcribed text for the audio file at ``audio_path``."""

    def transcribe_segments(
        self, audio_path: str, language: str | None = None
    ) -> dict:
        """Return the transcript with per-segment ``start``/``end`` timestamps.

        Shape: ``{"text": str, "segments": [{"start", "end", "text"}, ...]}``.
        The default has no timestamps; subclasses that can produce them (e.g.
        Whisper) should override this.
        """
        return {
            "text": self.transcribe(audio_path, language=language),
            "segments": [],
        }
