# Voice AI — Speech-to-Text & Sound Detection API

A FastAPI server that accepts audio files and either **transcribes** them to
text (local Whisper under `./model`, or **Cartesia** / **Deepgram** cloud STT)
or **detects sound events** such as a referee whistle. Ships with `whisper-tiny`,
the hosted `cartesia` and `deepgram` transcribers, and a built-in whistle
detector, and is built so new models/detectors can be added with a one-line
change.

## Features

- **File upload transcription** — `POST /transcribe` with any audio file.
- **Sound-event detection** — `POST /detect` to recognize non-speech sounds
  (e.g. a basketball whistle) that Whisper would otherwise hallucinate as text.
- **Combined analysis** — `POST /analyze` runs transcription **and** whistle
  detection on one upload, concurrently and independently.
- **Timestamps** — every transcribed segment and every whistle blow is tagged
  with the time (in seconds) at which it occurs.
- **VAD speech-gating** — a cheap voice-activity check runs first; if the upload
  has no speech, the transcription models/APIs are **skipped entirely** (no GPU
  inference, no paid cloud calls). VAD also bounds Whisper's word timestamps to
  where speech actually is, so the first word no longer starts at `0.0`.
- **Local or cloud transcription** — run Whisper locally, or send audio to a
  hosted STT (no GPU/weights needed): Cartesia's `ink-whisper` (`model=cartesia`)
  or Deepgram's `nova-3` (`model=deepgram`).
- **Pluggable models & detectors** — pick one per request; both are discovered
  from registries and loaded lazily.
- **GPU aware** — uses `cuda:0` when a GPU is available, otherwise CPU.
- **Self-documenting** — interactive API docs at `/docs` (Swagger UI).

## Architecture

```
                    ┌──────────────────────────────────────────────┐
   HTTP client      │                  main.py                      │
  (curl / app) ───► │              FastAPI application               │
                    │                                                │
                    │   GET  /health   GET /models   GET /detectors  │
                    │   POST /transcribe  (file, model, language)    │
                    │   POST /detect      (file, detector)           │
                    │   POST /analyze     (file, model, detector, …) │
                    └─────────┬───────────────────────────┬──────────┘
                resolve model │                            │ resolve detector
                              ▼                            ▼
            ┌──────────────────────────────┐  ┌──────────────────────────────┐
            │   transcription/registry.py  │  │   transcription/registry.py  │
            │   _FACTORIES (Transcriber)   │  │   _DETECTOR_FACTORIES         │
            │   lazy-loaded + cached       │  │   lazy-loaded + cached        │
            └───────────────┬──────────────┘  └───────────────┬──────────────┘
                            │ get_transcriber()                │ get_detector()
                            ▼                                  ▼
            ┌──────────────────────────────┐  ┌──────────────────────────────┐
            │   base.py (Transcriber)      │  │   whistle.py (WhistleDetector)│
            │   abstract load+transcribe   │  │   FFT tonal-peak detection    │
            └───────────────┬──────────────┘  │   pure numpy/librosa, no GPU  │
                            │ implemented by   └──────────────────────────────┘
              ┌─────────────┼─────────────────────────┐
              ▼             ▼                          ▼
   ┌────────────────┐ ┌────────────────┐ ┌──────────────────────────┐
   │  whisper.py    │ │  cartesia.py   │ │  deepgram.py             │
   │ WhisperTranscr.│ │ CartesiaTranscr│ │ DeepgramTranscriber      │
   │ (transformers) │ │ (cloud STT)    │ │ (cloud STT)              │
   └───────┬────────┘ └───────┬────────┘ └───────────┬──────────────┘
   loads weights from   POST api.cartesia.ai   POST api.deepgram.com
           ▼                  (ink-whisper)         (nova-3)
     ./model/whisper-tiny
     ./model/<future-model>
```

**Request flow** for `POST /transcribe`:

1. The uploaded file is written to a temporary path.
2. The requested `model` name is resolved through the registry to a
   `Transcriber` instance (loaded once, then cached).
3. The transcriber runs inference and returns plain text.
4. The temp file is deleted and the JSON response is returned.

**Request flow** for `POST /detect` is the same, except the `detector` name
resolves to a `WhistleDetector` (via `get_detector`) and the response is a
structured result (`whistle`, `count`, timestamped `events`) instead of text.

**Request flow** for `POST /analyze` runs a cheap **VAD** pass first: if the clip
has no speech, the transcribers are skipped entirely (only the detector runs).
Otherwise it fans out — the temp file is handed to both the resolved
`Transcriber` and the resolved `WhistleDetector`, which run concurrently in
separate worker threads. Their results — each with timestamps — are merged into
one JSON response, and a failure on either side is reported in that side's
`error` field without aborting the other.

### Layout

```
main.py                    FastAPI app and HTTP endpoints
transcription/
  __init__.py
  base.py                  Transcriber interface (load + transcribe[_segments])
  whisper.py               WhisperTranscriber — HF transformers ASR pipeline
  cartesia.py              CartesiaTranscriber — Cartesia hosted STT (cloud)
  deepgram.py              DeepgramTranscriber — Deepgram hosted STT (cloud)
  vad.py                   energy VAD — speech onset/offset (no weights)
  whistle.py               WhistleDetector — FFT whistle detection (no weights)
  registry.py              name -> Transcriber / Detector maps (lazy + cached)
model/
  whisper-tiny/            local Whisper weights
requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

### Cartesia API key (for cloud STT)

The `cartesia` transcriber sends audio to Cartesia's hosted STT, so it needs an
API key. Put it in a `.env` file at the project root under the name
`cartisa-api` (loaded automatically at startup):

```dotenv
cartisa-api="sk_car_..."
```

`.env` is git-ignored. Without it, the local `whisper-tiny` model still works;
only requests using `model=cartesia` will error.

### Deepgram API key (for cloud STT)

The `deepgram` transcriber sends audio to Deepgram's hosted STT, so it needs an
API key. Put it in the same `.env` file under the name `deepgram-api`:

```dotenv
deepgram-api="<your-deepgram-key>"
```

As with Cartesia, the local `whisper-tiny` model works without it; only requests
using `model=deepgram` will error.

## Running

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- Interactive docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

## API

### `GET /health`

```json
{ "status": "ok" }
```

### `GET /models`

Lists the models available for transcription.

```json
{ "default": "whisper-tiny", "models": ["cartesia", "deepgram", "whisper-tiny"] }
```

- `whisper-tiny` — local Whisper weights under `./model/whisper-tiny`.
- `cartesia` — Cartesia hosted `ink-whisper` STT (cloud; needs `cartisa-api`).
- `deepgram` — Deepgram hosted `nova-3` STT (cloud; needs `deepgram-api`).

### `POST /transcribe`

Multipart form fields:

| Field      | Type   | Required | Description                                   |
|------------|--------|----------|-----------------------------------------------|
| `file`     | file   | yes      | Audio to transcribe (wav, mp3, etc.)          |
| `model`    | string | no       | Model name (see `/models`). Default `whisper-tiny`. |
| `language` | string | no       | Language hint, e.g. `english`.                |

Example:

```bash
curl -F "file=@basketball-whistle.mp3" \
     -F "language=english" \
     http://localhost:8000/transcribe
```

Response:

```json
{ "model": "whisper-tiny", "language": "english", "text": "..." }
```

### Cloud transcription with Cartesia

Pass `model=cartesia` to transcribe with Cartesia's hosted `ink-whisper` STT
instead of the local Whisper model. No weights are downloaded and no GPU is
used — the audio is uploaded to Cartesia and the transcript is returned. This
requires the `cartisa-api` key in `.env` (see [Setup](#cartesia-api-key-for-cloud-stt)).

```bash
curl -F "file=@recording.wav" \
     -F "model=cartesia" \
     -F "language=english" \
     http://localhost:8000/transcribe
```

```json
{ "model": "cartesia", "language": "english", "text": "Hey how are you doing?" }
```

The same `model=cartesia` works on `/analyze`. Cartesia returns **word-level**
timestamps, so each word becomes its own entry in `transcription.segments`.
`whisper-tiny` also returns word-level segments now (see
[VAD & timestamps](#vad-resource-gating--timestamp-bounding)), but its word
boundaries are approximate. Language hints accept full names (`english`) or ISO
codes (`en`).

### Cloud transcription with Deepgram

Pass `model=deepgram` to transcribe with Deepgram's hosted `nova-3` STT. Like
Cartesia it uploads the audio and returns the transcript — no weights, no GPU —
and requires the `deepgram-api` key in `.env` (see
[Setup](#deepgram-api-key-for-cloud-stt)).

```bash
curl -F "file=@recording.wav" \
     -F "model=deepgram" \
     -F "language=english" \
     http://localhost:8000/transcribe
```

```json
{ "model": "deepgram", "language": "english", "text": "Hey how are you doing?" }
```

`model=deepgram` works on `/analyze` too. Deepgram also returns **word-level**
timestamps (smart-formatted, punctuated), so each word becomes its own entry in
`transcription.segments`. Language hints accept full names (`english`) or ISO
codes (`en`).

## VAD: resource-gating & timestamp bounding

A lightweight **voice-activity detector** (`transcription/vad.py`) runs before
transcription. It's pure signal processing — `librosa` energy thresholding, no
model weights, no GPU, fully offline — and serves two purposes:

**1. Skip silent uploads (save resources).** `/transcribe` and `/analyze` run a
cheap VAD pass on the audio first. If there's **no speech activity**, the
transcription models/APIs are not called at all — no Whisper GPU inference and
no paid Cartesia/Deepgram requests. The response comes back immediately with an
empty transcript and a `skipped` marker:

```json
{ "model": "deepgram", "language": "english", "text": "", "skipped": "no speech detected" }
```

On `/analyze`, every model is marked skipped, while the **whistle detector still
runs** (a whistle is a non-speech sound, so it isn't gated):

```json
{
  "transcriptions": {
    "cartesia":    { "text": "", "segments": [], "skipped": "no speech detected" },
    "deepgram":    { "text": "", "segments": [], "skipped": "no speech detected" },
    "whisper-tiny":{ "text": "", "segments": [], "skipped": "no speech detected" }
  },
  "whistle": { "whistle": true, "count": 1, "events": [ ... ] }
}
```

**2. Bound Whisper's word timestamps.** Whisper predicts word times from its own
attention, and on `whisper-tiny` those drift at the edges — the first word gets
pinned to `0.0` (leading silence isn't trimmed) and the last word overshoots
past the real audio. VAD knows where speech actually starts and ends, so each
word's `start`/`end` is **clipped into that speech window**. This is why
`whisper-tiny`'s first word starts at the true onset instead of `0.0`.

> VAD only knows *where speech is*, not *which word is where* — it cannot split a
> continuous phrase into individual words. So it fixes the **edges** of Whisper's
> word times; the **interior** word boundaries remain `whisper-tiny`'s
> approximate guesses. For tighter word boundaries, use a larger Whisper model or
> a forced-alignment tool (e.g. WhisperX).

**Tuning:** `vad.py` exposes a `top_db` threshold (default `30`). Lower it to
treat quieter audio as silence (more aggressive gating/trimming); raise it to
keep faint speech. `speech_intervals()` returns each speech region, while
`speech_span()` returns the overall `(onset, offset)` used for gating and
clamping.

## Detecting sounds (e.g. a whistle) vs. transcribing speech

`whisper-tiny` is a **speech-to-text** model. Given non-speech audio such as a
referee whistle it is *forced* to emit text and hallucinates words (commonly
`"shh"`, `"you"`, or `"Thank you"`). There is no Whisper setting that makes it
output `"whistle"` — recognizing a sound is a different task.

For that, use the **`/detect`** endpoint, which runs a sound-event detector
instead of transcription. The bundled `whistle` detector is pure signal
processing (no model weights, no GPU): a referee whistle is a loud, sustained,
narrow-band tone (~2-5 kHz), so it looks for that tonal peak holding for long
enough.

### `GET /detectors`

```json
{ "default": "whistle", "detectors": ["whistle"] }
```

### `POST /detect`

| Field      | Type   | Required | Description                                    |
|------------|--------|----------|------------------------------------------------|
| `file`     | file   | yes      | Audio to analyze (wav, mp3, etc.)              |
| `detector` | string | no       | Detector name (see `/detectors`). Default `whistle`. |

```bash
curl -F "file=@basketball-whistle.mp3" \
     http://localhost:8000/detect
```

Each whistle blow is returned as a **timestamped event** (so multiple whistles
in one clip are reported separately):

```json
{
  "detector": "whistle",
  "whistle": true,
  "count": 2,
  "events": [
    { "start": 0.49, "end": 1.05, "duration": 0.56, "confidence": 1.0 },
    { "start": 1.37, "end": 1.74, "duration": 0.37, "confidence": 1.0 }
  ]
}
```

If detection is too sensitive or not sensitive enough, tune the thresholds in
`WhistleDetector.__init__` (`transcription/whistle.py`): the `low_hz`/`high_hz`
band, `min_duration_s`, `peak_to_floor` (how far above the noise floor the tone
must rise), and `dominance`.

## Transcribe and detect together — `POST /analyze`

Runs the speech-to-text model(s) **and** the whistle detector on the *same*
upload, at the same time. By default it runs **every** model in `/models` (so
you can compare them side by side); pass `model` to run just one. Each
transcriber and the detector are fully independent — they run in parallel
worker threads, and if one fails the others still return (the failing side
reports an `error` field). Every result carries timestamps.

Multipart form fields:

| Field      | Type   | Required | Description                                   |
|------------|--------|----------|-----------------------------------------------|
| `file`     | file   | yes      | Audio to analyze (wav, mp3, etc.)             |
| `model`    | string | no       | Transcription model (see `/models`); use `cartesia` or `deepgram` for cloud STT. **Omit to run all models.** |
| `detector` | string | no       | Detector (see `/detectors`). Default `whistle`. |
| `language` | string | no       | Language hint, e.g. `english`.                |

Run every model (no `model` field):

```bash
curl -F "file=@recording.wav" \
     -F "language=english" \
     http://localhost:8000/analyze
```

Results are keyed by model name under `transcriptions`:

```json
{
  "models": ["cartesia", "deepgram", "whisper-tiny"],
  "detector": "whistle",
  "language": "english",
  "transcriptions": {
    "cartesia": {
      "text": "Hey how are you doing?",
      "segments": [
        { "start": 0.80, "end": 1.06, "text": "Hey" },
        { "start": 1.06, "end": 1.32, "text": "how" }
      ]
    },
    "deepgram": {
      "text": "Hey, how are you doing?",
      "segments": [
        { "start": 0.80, "end": 1.04, "text": "Hey," },
        { "start": 1.04, "end": 1.30, "text": "how" }
      ]
    },
    "whisper-tiny": {
      "text": "Hey, how are you doing?",
      "segments": [
        { "start": 0.80, "end": 1.40, "text": "Hey," },
        { "start": 1.40, "end": 1.64, "text": "are" },
        { "start": 1.76, "end": 2.40, "text": "doing?" }
      ]
    }
  },
  "whistle": {
    "whistle": false,
    "count": 0,
    "events": []
  }
}
```

To run a single model, pass `model` (e.g. `-F "model=cartesia"`); then
`transcriptions` contains just that one key. If any side errors, the others
still return and the failing side reports an `error` field.

This is the typical referee flow: the **whistle event** marks *when* play was
stopped, and the **transcription segments** capture the call that followed —
each with its own timestamp.

## Adding a new model

1. Place the model weights under `./model/<your-model>`.
2. Reuse `WhisperTranscriber` for Whisper-style models, or implement a new
   `Transcriber` subclass in `transcription/` for a different architecture:

   ```python
   from .base import Transcriber

   class MyTranscriber(Transcriber):
       def load(self) -> None:
           ...
       def transcribe(self, audio_path: str, language: str | None = None) -> str:
           ...
   ```

3. Register it in `transcription/registry.py`:

   ```python
   _FACTORIES = {
       "whisper-tiny": lambda: WhisperTranscriber("./model/whisper-tiny"),
       "my-model":     lambda: MyTranscriber("./model/my-model"),
   }
   ```

The model is now selectable via the `model` field on `/transcribe` (and
`/analyze`) and appears in `GET /models`.

## Adding a new detector

Detectors are independent of transcription models. A detector just needs a
`detect(audio_path) -> dict` method (and a no-op `load()`), then an entry in the
detector registry:

```python
# transcription/registry.py
_DETECTOR_FACTORIES = {
    "whistle":  lambda: WhistleDetector(),
    "buzzer":   lambda: BuzzerDetector(),   # your new detector
}
```

It is then selectable via the `detector` field on `/detect` (and `/analyze`)
and appears in `GET /detectors`. To recognize many sound types at once instead
of writing per-sound detectors, swap in a pretrained audio classifier (e.g.
the Audio Spectrogram Transformer) behind the same `detect()` interface.

## Notes

- Whisper expects 16 kHz mono audio. `librosa` / `soundfile` (in
  `requirements.txt`) let the pipeline resample arbitrary uploads automatically.
  The whistle detector resamples to 22.05 kHz so it can see the 2–5 kHz band;
  the VAD runs at 16 kHz.
- Models load lazily on first use and stay cached in memory for subsequent
  requests. The whistle detector and VAD have no weights, so they are ready
  immediately.
- Timestamps are in seconds from the start of the clip. Whisper emits word-level
  times from attention (approximate on `whisper-tiny`, then VAD-clamped to the
  speech window), Cartesia/Deepgram return their own word-level times, and
  whistle event times come directly from the spectrogram frames.
```
