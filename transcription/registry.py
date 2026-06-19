import os

from .base import Transcriber
from .cartesia import CartesiaTranscriber
from .deepgram import DeepgramTranscriber
from .whisper import WhisperTranscriber
from .whistle import WhistleDetector
from dotenv import load_dotenv
load_dotenv()

# -----------------------------------------------------------------------------
# Model registry
#
# Map a public model name -> a factory that builds its Transcriber.
# Each model's weights live under ./model/<dir>.
#
# To add a new model later:
#   1. Drop its weights into ./model/<your-model>
#   2. Implement a Transcriber subclass (or reuse WhisperTranscriber)
#   3. Add an entry here.
# -----------------------------------------------------------------------------
_FACTORIES = {
    "whisper": lambda: WhisperTranscriber(os.environ["Whisper"]),
    # Cloud STT via Cartesia (ink-whisper). No local weights; needs the
    # `cartisa-api` key in .env and network access.
    "cartesia": lambda: CartesiaTranscriber("ink-whisper"),
    # Cloud STT via Deepgram (nova-3). No local weights; needs the
    # `deepgram-api` key in .env and network access.
    "deepgram": lambda: DeepgramTranscriber("nova-3"),
}

# Models are loaded lazily and cached after first use.
_instances: dict[str, Transcriber] = {}

DEFAULT_MODEL = "whisper"


def available_models() -> list[str]:
    return sorted(_FACTORIES.keys())


def get_transcriber(name: str) -> Transcriber:
    if name not in _FACTORIES:
        raise KeyError(name)
    if name not in _instances:
        _instances[name] = _FACTORIES[name]()
    return _instances[name]


# -----------------------------------------------------------------------------
# Sound-event detectors
#
# Whisper is a *speech-to-text* model: given non-speech audio (e.g. a referee
# whistle) it is forced to emit text and hallucinates words like "shh". Sound
# events are a different task, so detectors live in their own registry and
# return structured results instead of a transcript.
# -----------------------------------------------------------------------------
_DETECTOR_FACTORIES = {
    "whistle": lambda: WhistleDetector(),
}

_detector_instances: dict[str, WhistleDetector] = {}

DEFAULT_DETECTOR = "whistle"


def available_detectors() -> list[str]:
    return sorted(_DETECTOR_FACTORIES.keys())


def get_detector(name: str) -> WhistleDetector:
    if name not in _DETECTOR_FACTORIES:
        raise KeyError(name)
    if name not in _detector_instances:
        _detector_instances[name] = _DETECTOR_FACTORIES[name]()
    return _detector_instances[name]
