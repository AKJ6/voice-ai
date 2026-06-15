import os

import requests

from .base import Transcriber
from .segments import group_into_phrases

# Deepgram hosted batch speech-to-text. Like CartesiaTranscriber this loads no
# local weights — it uploads the audio to Deepgram and returns the transcript.
# See https://developers.deepgram.com/reference/listen-remote-audio
DEEPGRAM_STT_URL = "https://api.deepgram.com/v1/listen"

# Whisper accepts full language names ("english"); Deepgram wants BCP-47 / ISO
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


class DeepgramTranscriber(Transcriber):
    """Cloud speech-to-text via Deepgram's hosted STT API (e.g. nova-3).

    The API key is read from the ``deepgram-api`` entry in ``.env`` (loaded at
    startup). Audio is sent to Deepgram, so this needs network access but no
    GPU or local model weights.
    """

    def __init__(self, model: str = "nova-3", api_key_env: str = "deepgram-api"):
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
                f"Deepgram API key not found: set '{self.api_key_env}' in .env"
            )
        self._api_key = key

    def _post(self, audio_path: str, language: str | None) -> dict:
        self.load()

        # Deepgram options go in the query string. smart_format/punctuate clean
        # up the transcript; word-level timestamps are returned by default.
        params = {
            "model": self.model,
            "smart_format": "true",
            "punctuate": "true",
        }
        iso = _to_iso(language)
        if iso:
            params["language"] = iso

        with open(audio_path, "rb") as audio:
            resp = requests.post(
                DEEPGRAM_STT_URL,
                headers={"Authorization": f"Token {self._api_key}"},
                params=params,
                data=audio,
                timeout=120,
            )
        resp.raise_for_status()
        return resp.json()

    def _alternative(self, result: dict) -> dict:
        # Drill into Deepgram's nested response to the first channel's best
        # alternative, tolerating empty/missing audio without raising.
        channels = (result.get("results") or {}).get("channels") or []
        if not channels:
            return {}
        alternatives = channels[0].get("alternatives") or []
        return alternatives[0] if alternatives else {}

    def transcribe(self, audio_path: str, language: str | None = None) -> str:
        alt = self._alternative(self._post(audio_path, language))
        return (alt.get("transcript") or "").strip()

    def transcribe_segments(self, audio_path: str, language: str | None = None) -> dict:
        # Deepgram returns word-level timestamps; group the words into
        # phrase-level segments (one timestamp per spoken phrase, split on pauses).
        alt = self._alternative(self._post(audio_path, language))
        words = [
            {
                "start": word.get("start"),
                "end": word.get("end"),
                "text": (word.get("punctuated_word") or word.get("word") or "").strip(),
            }
            for word in alt.get("words", [])
        ]
        return {
            "text": (alt.get("transcript") or "").strip(),
            "segments": group_into_phrases(words),
        }
