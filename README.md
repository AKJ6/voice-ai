# Voice AI — Speech-to-Text & Sound Detection API

A FastAPI server that accepts audio files and either **transcribes** them to
text (local Whisper under `./model`, or **Cartesia** / **Deepgram** cloud STT)
or **detects sound events** such as a referee whistle. Ships with `whisper`,
the hosted `cartesia` and `deepgram` transcribers, and a built-in whistle
detector, and is built so new models/detectors can be added with a one-line
change.

## Features

- **File upload transcription** — `POST /transcribe` with any audio file.
- **Sound-event detection** — `POST /detect` to recognize non-speech sounds
  (e.g. a basketball whistle) that Whisper would otherwise hallucinate as text.
- **Combined analysis** — `POST /analyze` runs transcription **and** whistle
  detection on one upload, concurrently and independently.
- **Game-event timeline** — `POST /events` maps the transcript against the regex
  sets in `regx.json` and merges the matches with whistle blows into a single
  **time-ordered** list of events (e.g. `Stop game` → `Whistle detected` →
  `Start game`), each with its timestamp. New event types are added by editing
  `regx.json` — no code change (see [Game-event timeline](#game-event-timeline--post-events)).
- **Live game-event stream** — `WS /events/live` is the near-real-time
  counterpart of `/events`: a client streams microphone audio over a WebSocket
  and receives the **same** events (commands + whistles) as they happen, through
  the identical `regx.json` + `build_timeline` pipeline. Speech is endpointed by
  VAD and transcribed with **Faster-Whisper** (real word timestamps); whistle
  detection runs in parallel on the continuous stream. See
  [Live events over WebSocket](#live-events-over-websocket--ws-eventslive).
- **Timestamped segments** — every backend returns timestamped `segments`, and
  every whistle blow is tagged with the time (in seconds) at which it occurs.
  Cartesia/Deepgram emit word-level times that are grouped into **phrases**;
  `whisper` segments are **VAD-timed 30 s windows** (see below).
- **VAD speech-gating** — a cheap voice-activity check runs first; if the upload
  has no speech, the transcription models/APIs are **skipped entirely** (no GPU
  inference, no paid cloud calls). VAD also **provides Whisper's timestamps**:
  Whisper is asked only for text, and the segment start/end come from the VAD
  speech regions (asking `whisper` for its own timestamps makes it
  hallucinate — see [VAD](#vad-resource-gating--whisper-timestamps)).
- **Long-audio safe** — Whisper transcribes in **30 s windows** so long clips
  don't trigger the sequential long-form decoder, which loops and hallucinates
  on a tiny model.
- **Local or cloud transcription** — run Whisper locally, or send audio to a
  hosted STT (no GPU/weights needed): Cartesia's `ink-whisper` (`model=cartesia`)
  or Deepgram's `nova-3` (`model=deepgram`).
- **Pluggable models & detectors** — pick one per request; both are discovered
  from registries and loaded lazily.
- **CPU or GPU** — Whisper's compute device is a switch (`WHISPER_DEVICE`):
  auto-detect by default, or force `cpu` / `cuda:0`.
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
                    │   POST /events      (file, model, detector, …) │
                    │   WS   /events/live (live mic stream)          │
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
     ./model/whisper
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

**Request flow** for `POST /events` is `/analyze` plus an interpretation step:
after transcription and whistle detection run (same VAD gate, same concurrency),
`transcription/events.py` matches the transcript segments against the `regx.json`
pattern sets and merges the matches with the whistle blows into one
time-sorted event timeline.

**Connection flow** for `WS /events/live` keeps the *same* interpretation step
but feeds it from a live stream instead of a file. The thin WebSocket handler in
`main.py` does transport only — it creates a `LiveEventSession`
(`transcription/live.py`) and forwards incoming PCM frames to it. The session
buffers the audio, uses **Silero VAD** to detect when a phrase ends, hands each
finalized utterance to **Faster-Whisper** for transcription, and runs whistle
detection **in parallel** on the continuous stream. Both feed the same
`build_timeline` → `regx.json` matcher, so events are emitted back over the
socket in the identical shape as `/events` (see
[Live events over WebSocket](#live-events-over-websocket--ws-eventslive)).

### Layout

```
main.py                    FastAPI app and HTTP endpoints
regx.json                  game-event regex pattern sets (drives /events)
transcription/
  base.py                  Transcriber interface (load + transcribe[_segments])
  whisper.py               WhisperTranscriber — HF transformers ASR pipeline
  faster_whisper.py        FasterWhisperTranscriber — CTranslate2, file + array (live STT)
  cartesia.py              CartesiaTranscriber — Cartesia hosted STT (cloud)
  deepgram.py              DeepgramTranscriber — Deepgram hosted STT (cloud)
  streaming.py             StreamingTranscriber protocol + live-backend registry
  live.py                  LiveEventSession — VAD-endpointed live event pipeline
  vad.py                   Silero neural VAD — speech onset/offset (+ streaming endpointer)
  events.py                map transcript + whistles -> game-event timeline
  segments.py              group word timestamps into phrase-level segments
  whistle.py               WhistleDetector — FFT whistle detection (no weights)
  clip_timing.py           resolve real-world clip/stream start -> absolute timestamps
  registry.py              name -> Transcriber / Detector maps (lazy + cached)
client/
  live_mic.py              microphone -> WS /events/live streaming client
model/
  whisper/            local Whisper weights (default model)
  whisper-base/            local Whisper weights (larger, more accurate)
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

`.env` is git-ignored. Without it, the local `whisper` model still works;
only requests using `model=cartesia` will error.

### Deepgram API key (for cloud STT)

The `deepgram` transcriber sends audio to Deepgram's hosted STT, so it needs an
API key. Put it in the same `.env` file under the name `deepgram-api`:

```dotenv
deepgram-api="<your-deepgram-key>"
```

As with Cartesia, the local `whisper` model works without it; only requests
using `model=deepgram` will error.

### Whisper compute device (CPU / GPU)

Local Whisper can run on the CPU or an NVIDIA GPU. Choose with the
`WHISPER_DEVICE` entry in `.env` (also loaded at startup):

```dotenv
# auto | cpu | cuda | cuda:0
WHISPER_DEVICE="cpu"
```

| Value | Meaning |
|-------|---------|
| `auto` (default) | use the GPU if CUDA is available, otherwise the CPU |
| `cpu` | force CPU — works on any machine, no GPU needed |
| `cuda` / `cuda:0` | force the **first** NVIDIA GPU |
| `cuda:1`, `cuda:2`, … | force a **specific** GPU by index |

**What is `cuda:0`?** CUDA is NVIDIA's GPU compute platform, and `cuda:N` names
*which* GPU to run on — `cuda:0` is the first GPU in the machine, `cuda:1` the
second, and so on (the `:0` is just the device index, counting from zero). `cpu`
runs the model on the processor instead. On a single-GPU machine you'll only
ever use `cuda:0`.

Precedence is **constructor arg → `WHISPER_DEVICE` → auto-detect**. If you ask
for a GPU but none is present, it logs a warning and falls back to CPU instead
of crashing. The chosen device is printed on first load, e.g.
`[whisper] loading './model/whisper' on cpu`. The device only applies to
the **local** Whisper model; Cartesia and Deepgram run on their own cloud
hardware. Whisper loads lazily, so set this **before** the first transcription
request (a server restart re-reads `.env`).

### Faster-Whisper (the live `/events/live` model)

The live endpoint transcribes with **Faster-Whisper** (CTranslate2), chosen for
its speed and **real word-level timestamps**. Its model and device are
configured in `.env` — the model name lives there, it is **not** hard-coded:

```dotenv
# size name (tiny | base | small | medium | large-v3) or a CTranslate2 model dir
FASTER_WHISPER_MODEL="base"
# auto | cpu | cuda   (auto falls back to CPU if the GPU libraries are missing)
FASTER_WHISPER_DEVICE="auto"
```

| `FASTER_WHISPER_DEVICE` | Meaning |
|-------------------------|---------|
| `auto` (default) | use the GPU **only if** CTranslate2's CUDA libraries are loadable, else CPU |
| `cpu` | force CPU (`int8`) — works anywhere |
| `cuda` / `gpu` | force the GPU (`float16`) |

A size name (e.g. `base`) is downloaded and cached on first use; a path is loaded
as-is. The chosen device/compute type is printed on first load, e.g.
`[faster-whisper] loading 'base' on cuda (float16)`. Override the compute type
with `FASTER_WHISPER_COMPUTE_TYPE` (e.g. `int8_float16`) if needed.

> **GPU note.** CTranslate2 links its **own** cuBLAS/cuDNN, separate from
> torch's — `torch.cuda.is_available()` being true is *not* enough. If
> `libcublas.so.12` / `libcudnn.so.9` aren't on the loader path, `auto` cleanly
> falls back to CPU (it probes before committing). To run the live model on the
> GPU, install the wheels into your venv:
> `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`. `auto` then upgrades to
> CUDA on the next start. An unrecognized device value (e.g. a typo) logs a
> warning and is treated as `auto` rather than silently using the CPU.

### Toggling whistle detection per endpoint

Whistle detection runs on four endpoints — `/detect`, `/analyze`, `/events`, and
`/events/live`. Each can be **turned on or off independently** from `.env`, with
no code change. All four default to **on**; set a flag to a falsy value to skip
whistle detection on that endpoint only:

```dotenv
# on | off  (also accepts true/false, 1/0, yes/no — default: on)
WHISTLE_DETECT="on"     # POST /detect
WHISTLE_ANALYZE="on"    # POST /analyze
WHISTLE_EVENTS="on"     # POST /events
WHISTLE_LIVE="on"       # WS   /events/live
```

| Flag | Endpoint | When `off` |
|------|----------|------------|
| `WHISTLE_DETECT`  | `POST /detect`       | returns an empty result marked `"disabled"` (the detector is the whole endpoint) |
| `WHISTLE_ANALYZE` | `POST /analyze`      | transcription still runs; `whistle` is `{"disabled": "whistle detection disabled"}` |
| `WHISTLE_EVENTS`  | `POST /events`       | the timeline contains **no** `whistle` events — spoken commands only |
| `WHISTLE_LIVE`    | `WS /events/live`    | the live whistle worker is never started; only command events stream back |

When a flag is `off` the detector for that endpoint is **never loaded or run**
(no FFT pass, no extra worker thread) — so it's also a way to shed work when you
only care about speech. Flags are read at startup, so restart the server after
editing `.env`. An unset or unrecognized value falls back to **on**.

## Running

Run it directly — this serves on **port 8000** (host `0.0.0.0`, reload on):

```bash
python main.py
```

Or launch with uvicorn explicitly:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The host and port are configurable via the `HOST` and `PORT` env vars
(defaults `0.0.0.0` and `8000`).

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
{ "default": "whisper", "models": ["cartesia", "deepgram", "whisper"] }
```

- `whisper` — local Whisper weights under `./model/whisper`.
- `cartesia` — Cartesia hosted `ink-whisper` STT (cloud; needs `cartisa-api`).
- `deepgram` — Deepgram hosted `nova-3` STT (cloud; needs `deepgram-api`).

### `POST /transcribe`

Multipart form fields:

| Field      | Type   | Required | Description                                   |
|------------|--------|----------|-----------------------------------------------|
| `file`     | file   | yes      | Audio to transcribe (wav, mp3, etc.)          |
| `model`    | string | no       | Model name (see `/models`). Default `whisper`. |
| `language` | string | no       | Language hint, e.g. `english`.                |

Example:

```bash
curl -F "file=@output.wav" \
     -F "language=english" \
     http://localhost:8000/transcribe
```

Response:

```json
{ "model": "whisper", "language": "english", "text": "..." }
```

### Cloud transcription with Cartesia

Pass `model=cartesia` to transcribe with Cartesia's hosted `ink-whisper` STT
instead of the local Whisper model. No weights are downloaded and no GPU is
used — the audio is uploaded to Cartesia and the transcript is returned. This
requires the `cartisa-api` key in `.env` (see [Setup](#cartesia-api-key-for-cloud-stt)).

```bash
curl -F "file=@output.wav" \
     -F "model=cartesia" \
     -F "language=english" \
     http://localhost:8000/transcribe
```

```json
{ "model": "cartesia", "language": "english", "text": "Hey how are you doing?" }
```

The same `model=cartesia` works on `/analyze`. Cartesia returns word-level
timestamps internally, which are then grouped into **phrase-level**
`transcription.segments` (see [Phrase-level segments](#phrase-level-segments)).
Language hints accept full names (`english`) or ISO codes (`en`).

### Cloud transcription with Deepgram

Pass `model=deepgram` to transcribe with Deepgram's hosted `nova-3` STT. Like
Cartesia it uploads the audio and returns the transcript — no weights, no GPU —
and requires the `deepgram-api` key in `.env` (see
[Setup](#deepgram-api-key-for-cloud-stt)).

```bash
curl -F "file=@output.wav" \
     -F "model=deepgram" \
     -F "language=english" \
     http://localhost:8000/transcribe
```

```json
{ "model": "deepgram", "language": "english", "text": "Hey how are you doing?" }
```

`model=deepgram` works on `/analyze` too. Deepgram returns smart-formatted,
punctuated word-level timestamps internally, which are grouped into
**phrase-level** `transcription.segments` (see
[Phrase-level segments](#phrase-level-segments)). Language hints accept full
names (`english`) or ISO codes (`en`).

## VAD: resource-gating & Whisper timestamps

A **voice-activity detector** (`transcription/vad.py`) runs before
transcription. It uses **Silero VAD** — a tiny bundled neural speech/non-speech
model (no network, no GPU, fully offline). Unlike a plain energy threshold,
Silero actually models speech, so loud **non-speech** (crowd noise, a referee
whistle, ball thuds) is correctly treated as silence instead of being mistaken
for speech because it happens to be loud. It serves two purposes:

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
    "whisper":{ "text": "", "segments": [], "skipped": "no speech detected" }
  },
  "whistle": { "whistle": true, "count": 1, "events": [ ... ] }
}
```

**2. Provide Whisper's timestamps.** `whisper` is **not** asked for its own
timestamps. Requesting them (`return_timestamps`) forces the model to interleave
timestamp tokens with the text, and on this tiny model that wrecks the output —
it invents words (`"applause"`, `"snorkey"`) and loops. So in
`transcribe_segments` Whisper's only job is the **words**: each 30 s window is
decoded with no timestamps (the clean decode), and the segment's `start`/`end`
come straight from the **VAD speech regions** inside that window. Silent windows
have no speech regions and are skipped — no audio reaches Whisper, so it has
nothing to hallucinate on.

> This makes `whisper` segments **coarser** — one per 30 s speech window,
> not per word — but the text stays clean. The window is decoded as a whole on
> purpose: fed an isolated 1–2 s VAD interval, `whisper` loses context and
> hallucinates (`"Thank you."`, `"It's so cold."`). For finer, reliable
> per-phrase Whisper timestamps, use a larger model (`whisper-base`/`small`),
> which tolerates both short clips and timestamp requests. Cartesia/Deepgram keep
> their word-level → phrase segments regardless.

**Tuning:** `vad.py` exposes a `threshold` (default `0.5`) — the speech
probability above which a window counts as speech. Lower it to catch quieter/low
speech (more permissive); raise it to be stricter. `speech_intervals()` returns
each speech region (these become Whisper's segment times), while `speech_span()`
returns the overall `(onset, offset)` used for the speech gate.

## Phrase-level segments

The **cloud** backends (Cartesia, Deepgram) produce **word-level** timestamps
internally, but a timestamp per word is noisy to consume. So
`transcription/segments.py` groups consecutive words into **phrases**: words
spoken back-to-back share one segment, and a new segment begins only when the
silence between two words exceeds a pause threshold. Each `transcription.segments`
entry is therefore one phrase with a single `start`/`end`:

```json
"segments": [
  { "start": 9.76,  "end": 11.36, "text": "So stall the game." },
  { "start": 16.95, "end": 17.90, "text": "Hey." },
  { "start": 19.19, "end": 20.55, "text": "How are you doing?" }
]
```

**Tuning:** the pause threshold is `PHRASE_GAP_S` in `segments.py` (default
`0.7` seconds). Lower it to split into shorter phrases; raise it to merge across
longer pauses (e.g. `1.5` keeps `"Hey."` and `"How are you doing?"` as one
segment). This grouping applies to the **cloud** backends only —
`whisper` segments are VAD-timed 30 s windows (see
[VAD](#vad-resource-gating--whisper-timestamps)), not word-grouped phrases.

## Long audio & Whisper (the 30 s window)

Whisper's receptive field is **30 seconds**. Handing the local model a longer
clip in one shot triggers the transformers pipeline's *sequential long-form*
decoder, which on `whisper` gets stuck in a generation loop and emits the
same phrase endlessly (`"so stop, so stop, so stop…"`). So both paths keep
Whisper to 30 s windows:

- **`transcribe`** (plain text) sets `chunk_length_s=30`, letting the pipeline
  split, batch, and stitch the windows.
- **`transcribe_segments`** walks the audio in 30 s windows itself and decodes
  each one independently — no `chunk_length_s`, no `return_timestamps` — so the
  text stays clean and the timestamps come from VAD (see
  [VAD](#vad-resource-gating--whisper-timestamps)).

As a belt-and-suspenders, decoding also sets `no_repeat_ngram_size=3`, which
forbids any 3-word sequence from repeating and breaks the loop even within a
single repetitive window. A larger Whisper model transcribes each window more
accurately still.

## Detecting sounds (e.g. a whistle) vs. transcribing speech

`whisper` is a **speech-to-text** model. Given non-speech audio such as a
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
curl -F "file=@output.wav" \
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

To disable this endpoint entirely, set `WHISTLE_DETECT=off` in `.env` (see
[Toggling whistle detection per endpoint](#toggling-whistle-detection-per-endpoint));
it then returns `{"detector": "...", "whistle": false, "count": 0, "events": [],
"disabled": "whistle detection disabled"}`.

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
curl -F "file=@output.wav" \
     -F "language=english" \
     http://localhost:8000/analyze
```

Results are keyed by model name under `transcriptions`:

```json
{
  "models": ["cartesia", "deepgram", "whisper"],
  "detector": "whistle",
  "language": "english",
  "transcriptions": {
    "cartesia": {
      "text": "Hey how are you doing?",
      "segments": [
        { "start": 0.80, "end": 2.42, "text": "Hey how are you doing?" }
      ]
    },
    "deepgram": {
      "text": "Hey, how are you doing?",
      "segments": [
        { "start": 0.80, "end": 2.16, "text": "Hey, how are you doing?" }
      ]
    },
    "whisper": {
      "text": "Hey, how are you doing?",
      "segments": [
        { "start": 0.80, "end": 2.40, "text": "Hey, how are you doing?" }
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

Set `WHISTLE_ANALYZE=off` in `.env` to skip whistle detection here (see
[Toggling whistle detection per endpoint](#toggling-whistle-detection-per-endpoint)):
transcription still runs, and `whistle` comes back as
`{"disabled": "whistle detection disabled"}`.

## Game-event timeline — `POST /events`

Where `/analyze` returns the *raw* transcript and whistle blows, `/events` goes
one step further: it interprets them. The transcript is matched against the
**regex sets** in `regx.json`, and each match — plus every whistle blow — becomes
a named event. All events are merged into **one list sorted by time**, so the
response reads in the order things happened in the audio.

For a clip that says *"stop the game"*, then a 🔊 whistle, then *"start the
game"*:

```bash
curl -F "file=@output.wav" \
     -F "language=english" \
     http://localhost:8000/events
```

```json
{
  "model": "whisper",
  "detector": "whistle",
  "language": "english",
  "events": [
    { "event": "stop_game",  "start": 0.5, "end": 1.8,
      "absolute_start": "2026-06-19T19:29:59.500+05:30", "absolute_end": "2026-06-19T19:30:00.800+05:30",
      "timestamp_source": "recording_metadata" },
    { "event": "whistle",    "start": 2.5, "end": 3.0,
      "absolute_start": "2026-06-19T19:30:01.500+05:30", "absolute_end": "2026-06-19T19:30:02.000+05:30",
      "timestamp_source": "recording_metadata" },
    { "event": "start_game", "start": 3.5, "end": 4.9,
      "absolute_start": "2026-06-19T19:30:02.500+05:30", "absolute_end": "2026-06-19T19:30:03.900+05:30",
      "timestamp_source": "recording_metadata" }
  ],
  "transcript": "so stop the game okay start the game",
  "transcription_error": null,
  "whistle_error": null
}
```

### Real-world (absolute) timestamps

Every event carries **two** timestamps so the timeline works both for clip
playback and for correlation with real-world systems:

- **`start` / `end`** — seconds from the start of the clip. **Unchanged**; use
  these for seeking within the recording or debugging. Clients that only read
  these keep working exactly as before — the absolute fields are purely additive.
- **`absolute_start` / `absolute_end`** — ISO 8601 wall-clock times rendered in
  the configured `DEFAULT_TIMEZONE` (e.g. `2026-06-19T19:29:59.500+05:30` for
  `Asia/Kolkata`, or `...Z` when it's UTC), so an event can be lined up against
  databases, scoreboards, sensor streams, or other cameras. The offset is always
  explicit, so the value is unambiguous regardless of zone.

Absolute times are computed as `clip_start_time + start` / `clip_start_time +
end`, where `clip_start_time` is the clip's real-world start. **`timestamp_source`**
reports how that anchor was found, in priority order:

| `timestamp_source`     | Meaning |
|------------------------|---------|
| `recording_metadata`   | The upload's *recorded-at* tag (e.g. a camera's QuickTime `creationdate`, or `DATE_RECORDED`). Most accurate. |
| `creation_metadata`    | The file's container `creation_time` tag (when it was written/muxed). |
| `upload_time_estimate` | No metadata in the file — estimated as `request_received_time − media_duration`. Approximate (network/queue delay not accounted for). |

Metadata is read with `ffprobe` (bundled with ffmpeg), so it works for both
audio and video uploads. An event with no relative time (rare) reports `null`
absolute times but still records the source.

**Timezone (`DEFAULT_TIMEZONE`).** Set the output (and naive-metadata) timezone
in `.env` — an IANA name (`Asia/Kolkata`, `America/New_York`) or a fixed offset
(`+05:30`). It does two things: (1) the `absolute_*` fields are rendered in this
zone, and (2) any metadata tag written *without* an offset is interpreted as
being in this zone. Tags that already carry an offset are honoured as-is.
Defaults to `UTC` (output as `...Z`).

Multipart form fields (same shape as `/analyze`):

| Field      | Type   | Required | Description                                   |
|------------|--------|----------|-----------------------------------------------|
| `file`     | file   | yes      | Audio to analyze (wav, mp3, etc.)             |
| `model`    | string | no       | Transcription model (see `/models`). Default `whisper`. |
| `detector` | string | no       | Detector (see `/detectors`). Default `whistle`. |
| `language` | string | no       | Language hint, e.g. `english`.                |

**How matching works.** Each transcript **segment** (the current timestamp
system — see [VAD](#vad-resource-gating--whisper-timestamps)) is tested,
case-insensitively, against every pattern set, in pattern order (the first
matching regex wins). On a hit it emits one event with the `event` name and a
`start`/`end`. Whistle blows become `whistle` events with the detector's
timestamps. The same VAD gate applies: a silent clip skips transcription (empty
`transcript`) but the whistle detector still runs.

Set `WHISTLE_EVENTS=off` in `.env` to drop whistle detection here (see
[Toggling whistle detection per endpoint](#toggling-whistle-detection-per-endpoint));
the timeline then holds **only** the spoken-command events — no `whistle`
entries — and `whistle_error` stays `null`.

**Per-command timestamps (Whisper only).** A `whisper` segment is a coarse
30 s VAD window that can hold *several* commands, so tagging every command with
the whole window's span would be wrong. For `model=whisper`, the event's
`start`/`end` are therefore **estimated** by where the matched phrase sits inside
the segment text, using **character-weighted interpolation**: the segment's
duration is spread across its words' character counts (longer words take
proportionally longer to say than short ones), and the command's span is read off
the cumulative character position of its first and last words.

```text
seconds_per_char = (segment_end - segment_start) / total_characters
command_start    = segment_start + chars_before_command    * seconds_per_char
command_end      = segment_start + chars_until_command_end  * seconds_per_char
```

For the segment *"this is a test for voice AI stop the game start the game"*
(`start=2.7`, `end=14.2`, 44 characters), this estimates `stop_game` at
`8.189–11.064` and `start_game` at `11.064–14.2`, instead of giving both the full
`2.7–14.2` window. These are **estimates**, not measured word times — the cloud
backends (Cartesia/Deepgram) return real word timestamps grouped into tight
phrase segments, so they skip interpolation and use the segment span directly.
The whole estimate is isolated in `_interpolate_timestamps` in
`transcription/events.py`; if a model later exposes real word timestamps (e.g.
Faster-Whisper with `word_timestamps=True`), feed those per-word segments and
the interpolation is bypassed.

**Config-driven events.** Event types come straight from `regx.json` — there is
no hard-coded list. Each top-level key is a `<name>_patterns` set of regexes, and
matches surface as event `<name>`:

```json
{
  "start_game_patterns": ["\\bstart\\s+the\\s+game\\b", "\\bbegin\\s+the\\s+game\\b"],
  "stop_game_patterns":  ["\\bstop\\s+the\\s+game\\b",  "\\bgame\\s+over\\b"]
}
```

Add a new set (e.g. `"timeout_patterns": [...]`) and a `timeout` event appears
automatically — no code change. The event name is the key with `_patterns`
stripped (`stop_game_patterns` → `stop_game`); rename the key to change it.

## Live events over WebSocket — `WS /events/live`

`/events/live` is the **live** counterpart of `/events`: instead of uploading a
finished clip, a client streams microphone audio and gets events back as they
happen. It is built so the recognition logic is **shared, not duplicated** —
every finalized utterance flows through the exact same `build_timeline` +
`regx.json` matcher as `/events`, so the two endpoints always agree on what
counts as an event and emit the identical event shape.

### Pipeline

```
mic (client)  ──16 kHz mono PCM frames──►  WS /events/live  ──►  LiveEventSession
                                                                  │
                              ┌───────────────────────────────────┴───────────┐
                              │                                                │
                        Silero VAD (endpointing)                   Whistle detector
                        speech → silence → finalize                (continuous stream,
                              │                                      parallel to VAD)
                        Faster-Whisper transcribe                          │
                              │                                            │
                              └──────────►  build_timeline (regx.json)  ◄───┘
                                                  │
                                       dedup/cooldown + absolute timestamps
                                                  │
                                          events streamed back
```

- **VAD endpointing, not fixed chunks.** Audio is buffered and split on *speech
  boundaries* — a phrase is finalized only after a short trailing silence — so a
  command is never cut across a chunk boundary. This aligns with the whole-phrase
  regex matcher.
- **Whistle runs in parallel, independent of VAD.** Whistles read as *non-speech*,
  so the detector observes the continuous stream on its own cadence rather than
  being gated by speech detection. It can be turned off with `WHISTLE_LIVE=off`
  in `.env` (see [Toggling whistle detection per endpoint](#toggling-whistle-detection-per-endpoint)) —
  the whistle worker is then never started and only command events stream back.
- **Dedup / cooldown.** An identical event is suppressed if it repeats within a
  short cooldown window (default ~1 s), smoothing over duplicate/overlapping
  detections.
- **Near-real-time, by design.** An event for a phrase lands roughly
  `phrase_duration + silence_threshold + transcription_time` after it was spoken.
  There is no partial-hypothesis correction — correctness and stability over
  minimum latency.

### Protocol

The client sends:

| Frame | Payload | When |
|-------|---------|------|
| text  | `{"type":"start","model":"faster-whisper","language":"english","started_at":"<ISO 8601>"}` | once, before audio (optional — defaults apply) |
| binary | 16 kHz, mono, 16-bit little-endian PCM | continuously |
| text  | `{"type":"stop"}` | to flush and close cleanly |

The server replies with text (JSON) frames, each tagged with a `type`:

| `type` | Meaning |
|--------|---------|
| `ready` | session created; reports `model`, `language`, `timestamp_source` |
| `transcript` | an utterance's text, for visibility (`text`, `start`) |
| `event` | one recognized event — **same shape as a `/events` item** |
| `error` | a non-fatal per-stage failure (`stage`, `detail`) |

An `event` frame:

```json
{ "type": "event", "event": "stop_game", "start": 7.35, "end": 8.51,
  "absolute_start": "2026-06-22T13:27:24.986+05:30",
  "absolute_end":   "2026-06-22T13:27:25.146+05:30",
  "timestamp_source": "stream_start_estimate" }
```

### Timestamps (same model as `/events`)

Every event carries clip-relative `start`/`end` **and** real-world
`absolute_start`/`absolute_end`, rendered in `DEFAULT_TIMEZONE` exactly like
`/events`. Because there is no media file to `ffprobe`, the anchor is resolved by
`resolve_stream_start` (the streaming sibling of `resolve_clip_start`):

| `timestamp_source` | Meaning |
|--------------------|---------|
| `recording_metadata` | the client sent a `started_at` (ISO 8601) in its `start` frame — used as the recording-start anchor. Offset honoured; a naive value is read in `DEFAULT_TIMEZONE`. |
| `stream_start_estimate` | no `started_at` — anchored to **when the stream connected**, in the configured timezone. The live counterpart of `/events`' `upload_time_estimate`. |

`start`/`end` are seconds from the **start of the session**, so they line up
with game clocks, recordings, and replay systems.

### Running it

Start the server as usual (`python main.py`), then run the bundled microphone
client from the project venv in a second terminal:

```bash
python client/live_mic.py --language english
# options: --host/--port or --uri, --model, --device <name|index>,
#          --block-ms, --started-at "<ISO 8601>"
```

It captures the mic at 16 kHz mono, streams it to `ws://localhost:8000/events/live`,
and prints transcripts and events as they arrive. Press Ctrl+C to stop. The
client is a deliberately thin, standalone sender — the same wire protocol can be
driven later by a browser, an Android app, or dedicated hardware without
changing the server.

### Swapping the streaming backend

`LiveEventSession` depends on a small `StreamingTranscriber` protocol
(`transcription/streaming.py`), not on Faster-Whisper directly — anything with a
`transcribe_array(audio, sample_rate, language)` method satisfies it. A future
Deepgram/Cartesia *streaming* client can be registered there and selected via the
`model` field with no changes to the session layer.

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
       "whisper": lambda: WhisperTranscriber("./model/whisper"),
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
  For file uploads the whistle detector resamples to 22.05 kHz so it can see the
  2–5 kHz band; on the **live** stream it analyzes the 16 kHz audio directly
  (the whistle band sits well under the 16 kHz Nyquist, so no resample is
  needed). The VAD runs at 16 kHz.
- Models load lazily on first use and stay cached in memory for subsequent
  requests. The whistle detector has no weights, so it is ready immediately;
  the Silero VAD model is tiny and bundled, loaded lazily on first use and then
  cached.
- Timestamps are in seconds from the start of the clip. `whisper` is not
  asked for timestamps (it hallucinates when it is) — its segment times come from
  **VAD** speech regions, one segment per 30 s window. Cartesia/Deepgram return
  their own word-level times, grouped into phrase-level `segments`. Whistle event
  times come directly from the spectrogram frames.
- Local Whisper runs on CPU or GPU via `WHISPER_DEVICE` (see
  [Whisper compute device](#whisper-compute-device-cpu--gpu)) and transcribes in
  30 s windows so long clips don't trigger long-form hallucination loops.
- The **live** endpoint uses Faster-Whisper, configured separately via
  `FASTER_WHISPER_MODEL` / `FASTER_WHISPER_DEVICE` (see
  [Faster-Whisper](#faster-whisper-the-live-eventslive-model)). It is independent
  of the file-based transcriber registry, so `/transcribe` and friends are
  unaffected.
```
