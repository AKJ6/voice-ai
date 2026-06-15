import os

import requests

from .base import Transcriber
from .segments import group_into_phrases

# Cartesia hosted batch speech-to-text. Unlike WhisperTranscriber this loads no
# local weights — it uploads the audio to Cartesia and returns the transcript.
# See https://docs.cartesia.ai/api-reference/stt/transcribe
CARTESIA_STT_URL = "https://api.cartesia.ai/stt"
CARTESIA_VERSION = "2026-03-01"

# Whisper accepts full language names ("english"); Cartesia wants ISO-639-1
# codes ("en"). Map the common ones and pass anything else through unchanged.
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
    return _LANGUAGE_CODES.get(language.strip().lower(), language.strip().lower())


class CartesiaTranscriber(Transcriber):
    """Cloud speech-to-text via Cartesia's hosted STT API (e.g. ink-whisper).

    The API key is read from the ``cartisa-api`` entry in ``.env`` (loaded at
    startup). Audio is sent to Cartesia, so this needs network access but no
    GPU or local model weights.
    """

    def __init__(self, model: str = "ink-whisper", api_key_env: str = "cartisa-api"):
        self.model = model
        self.api_key_env = api_key_env
        self._api_key: str | None = None

    def load(self) -> None:
        """Resolve the API key from the environment (cheap, no weights)."""
        if self._api_key is not None:
            return
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(
                f"Cartesia API key not found: set '{self.api_key_env}' in .env"
            )
        self._api_key = key

    def _post(
        self, audio_path: str, language: str | None, word_timestamps: bool = False
    ) -> dict:
        self.load()

        data = {"model": self.model}
        iso = _to_iso(language)
        if iso:
            data["language"] = iso
        if word_timestamps:
            data["timestamp_granularities[]"] = "word"

        with open(audio_path, "rb") as audio:
            resp = requests.post(
                CARTESIA_STT_URL,
                headers={
                    "X-API-Key": self._api_key,
                    "Cartesia-Version": CARTESIA_VERSION,
                },
                data=data,
                files={"file": (os.path.basename(audio_path), audio)},
                timeout=120,
            )
        resp.raise_for_status()
        return resp.json()

    def transcribe(self, audio_path: str, language: str | None = None) -> str:
        return (self._post(audio_path, language).get("text") or "").strip()

    def transcribe_segments(self, audio_path: str, language: str | None = None) -> dict:
        # Cartesia returns word-level timestamps; group the words into
        # phrase-level segments (one timestamp per spoken phrase, split on pauses).
        result = self._post(audio_path, language, word_timestamps=True)
        words = [
            {
                "start": word.get("start"),
                "end": word.get("end"),
                "text": (word.get("word") or "").strip(),
            }
            for word in result.get("words", [])
        ]
        return {
            "text": (result.get("text") or "").strip(),
            "segments": group_into_phrases(words),
        }
